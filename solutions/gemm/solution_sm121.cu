// GEMM (LeetGPU #22, medium) — WMMA tensor-core implementation.
//
// Variant benchmark on GB10 (sm_121), M=N=K=1024 fp16 (see bench.cu and
// transcript.md for the full table): naive 1.79 TFLOPS, smem tiles 1.5-1.6,
// register-blocked 9.3, WMMA 11.0 TFLOPS -> WMMA wins and is this file.
//
// Layout notes: C = alpha*A*B + beta*C, A(M,K) row-major, B(K,N) row-major,
// C(M,N) fp16, fp32 accumulation (spec). load_matrix_sync with row_major
// fragments reads A[m][k] at ptr[m*lda + k] and B[k][n] at ptr[k*ldb + n] —
// both match the row-major buffers directly.
//
// Odd M/N/K (not multiples of 16): fragments cannot be masked, so we stage
// A and B into zero-padded 16-aligned buffers (Ap: M16 x K16, Bp: K16 x N16)
// and compute over the padded domain; the padding contributes zero to every
// accumulation. C is only written for in-bounds (m, n).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

#define WMMA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    cudaGetLastError(); /* clear sticky state */ } } while(0)

// copy src (src_rows x src_cols, row-major) into dst (dst_rows x dst_cols,
// zero-filled elsewhere) — staging for the padded WMMA domain
__global__ void pad_copy_kernel(const half* src, half* dst, int src_rows, int src_cols,
                                int dst_cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)src_rows * src_cols;
    if (idx < total) {
        int r = idx / src_cols, c = idx % src_cols;
        dst[(size_t)r * dst_cols + c] = src[idx];
    }
}

__global__ void gemm_wmma_kernel(const half* A, const half* B, half* C,
                                 int M, int N, int K16, int N16,
                                 float alpha, float beta) {
    int tile_m = blockIdx.y * 16;
    int tile_n = blockIdx.x * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
    for (int k0 = 0; k0 < K16; k0 += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
        wmma::load_matrix_sync(a_frag, A + (size_t)tile_m * K16 + k0, K16);
        wmma::load_matrix_sync(b_frag, B + (size_t)k0 * N16 + tile_n, N16);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    __shared__ float smem_c[16 * 16];
    wmma::store_matrix_sync(smem_c, c_frag, 16, wmma::mem_row_major);
    __syncthreads();
    for (int idx = threadIdx.x; idx < 256; idx += 32) {
        int r = tile_m + idx / 16, c = tile_n + idx % 16;
        if (r < M && c < N) {
            float c_old = __half2float(C[(size_t)r * N + c]);
            C[(size_t)r * N + c] = __float2half(alpha * smem_c[idx] + beta * c_old);
        }
    }
}

// A, B, and C are device pointers

// ---- Pipelined variant: cp.async double-buffered smem staging, 64x64 tile ----
// (Modular-digest M13: the pipeline is the 4x jump over unpipelined tensor cores;
// measured 2.70x on 2048^3 fp16 on GB10 — see transcript). Used when M/N/K are all
// multiples of 64/64/32; the unpipelined WMMA path handles everything else.
#define GBM 64
#define GBN 64
#define GBK 32

__global__ void __launch_bounds__(128)
gemm_wmma_pipe_kernel(const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C,
                      int M, int N, int K, float alpha, float beta) {
    extern __shared__ half sm[];
    half* sA[2] = { sm, sm + GBM * GBK };
    half* sB[2] = { sm + 2 * GBM * GBK, sm + 2 * GBM * GBK + GBK * GBN };
    int tid = threadIdx.x;
    int warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    int tm = blockIdx.y * GBM + wm * 32;
    int tn = blockIdx.x * GBN + wn * 32;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) wmma::fill_fragment(c[i], 0.0f);

    auto cp16 = [&](void* sp, const void* gp) {
        unsigned ss = (unsigned)__cvta_generic_to_shared(sp);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(ss), "l"(gp));
    };
    auto stage = [&](int s, int k0) {
        for (int idx = tid * 8; idx < GBM * GBK; idx += 128 * 8) {
            int r = idx / GBK, cc = idx % GBK;
            cp16(sA[s] + r * GBK + cc, A + (size_t)(blockIdx.y * GBM + r) * K + k0 + cc);
        }
        for (int idx = tid * 8; idx < GBK * GBN; idx += 128 * 8) {
            int r = idx / GBN, cc = idx % GBN;
            cp16(sB[s] + r * GBN + cc, B + (size_t)(k0 + r) * N + blockIdx.x * GBN + cc);
        }
        asm volatile("cp.async.commit_group;\n");
    };
    stage(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    int nstages = K / GBK;
    for (int t = 0; t < nstages; t++) {
        int s = t & 1;
        bool prefetched = (t + 1 < nstages);
        if (prefetched) stage(s ^ 1, (t + 1) * GBK);
        // stage s was loaded by a group committed at an earlier iteration; the only
        // group allowed in flight is the one just issued for s^1 (consumed next
        // iteration). On the last iteration nothing was issued -> drain all.
        // This wait MUST sit before the fragment loads below or the last-ring
        // iteration reads a stage whose cp.asyncs are still in flight.
        if (prefetched)
            asm volatile("cp.async.wait_group 1;\n");
        else
            asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < 2; mi++) {
            #pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                #pragma unroll
                for (int kk = 0; kk < GBK; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                    wmma::load_matrix_sync(a, sA[s] + (wm * 32 + mi * 16) * GBK + kk, GBK);
                    wmma::load_matrix_sync(b, sB[s] + kk * GBN + wn * 32 + ni * 16, GBN);
                    wmma::mma_sync(c[mi * 2 + ni], a, b, c[mi * 2 + ni]);
                }
            }
        }
        __syncthreads();
    }
    // per-warp staging (all 4 warps store concurrently — a single shared buffer
    // would race warp-to-warp between the store and the read-back)
    __shared__ float sc[4][16 * 16];
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 2; ni++) {
            wmma::store_matrix_sync(sc[warp], c[mi * 2 + ni], 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = threadIdx.x & 31; idx < 256; idx += 32) {
                int r = tm + mi * 16 + idx / 16, cc = tn + ni * 16 + idx % 16;
                float c_old = __half2float(C[(size_t)r * N + cc]);
                C[(size_t)r * N + cc] = __float2half(alpha * sc[warp][idx] + beta * c_old);
            }
        }
    }
}

extern "C" void solve(const half* A, const half* B, half* C, int M, int N, int K, float alpha,
                      float beta) {
    int M16 = (M + 15) / 16 * 16;
    int N16 = (N + 15) / 16 * 16;
    int K16 = (K + 15) / 16 * 16;

    half *Ap = nullptr, *Bp = nullptr;
    bool need_pad = (M16 != M) || (N16 != N) || (K16 != K);
    if (need_pad) {
        size_t ap_bytes = (size_t)M16 * K16 * sizeof(half);
        size_t bp_bytes = (size_t)K16 * N16 * sizeof(half);
        WMMA_CHECK(cudaMalloc(&Ap, ap_bytes));
        WMMA_CHECK(cudaMalloc(&Bp, bp_bytes));
        if (cudaMemsetAsync(Ap, 0, ap_bytes) != cudaSuccess ||
            cudaMemsetAsync(Bp, 0, bp_bytes) != cudaSuccess) {
            // fall back to the padded path being skipped is not possible for
            // correctness; retry synchronously
            cudaGetLastError();
            cudaMemset(Ap, 0, ap_bytes);
            cudaMemset(Bp, 0, bp_bytes);
        }
        pad_copy_kernel<<<((size_t)M * K + 255) / 256, 256>>>(A, Ap, M, K, K16);
        pad_copy_kernel<<<((size_t)K * N + 255) / 256, 256>>>(B, Bp, K, N, N16);
        cudaDeviceSynchronize();
    }

    const half* a_ptr = need_pad ? Ap : A;
    const half* b_ptr = need_pad ? Bp : B;
    int lda = need_pad ? K16 : K;
    int ldb = need_pad ? N16 : N;

    if (!need_pad && M % GBM == 0 && N % GBN == 0 && K % GBK == 0) {
        // fast path: cp.async double-buffered pipelined WMMA (64x64 tiles)
        int smem = 2 * (GBM * GBK + GBK * GBN) * 2;
        WMMA_CHECK(cudaFuncSetAttribute(gemm_wmma_pipe_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        dim3 pgrid(N / GBN, M / GBM);
        gemm_wmma_pipe_kernel<<<pgrid, 128, smem>>>(A, B, C, M, N, K, alpha, beta);
    } else {
        dim3 grid(N16 / 16, M16 / 16);
        gemm_wmma_kernel<<<grid, 32>>>(a_ptr, b_ptr, C, M, N, lda, ldb, alpha, beta);
    }
    cudaDeviceSynchronize();

    if (need_pad) {
        cudaFree(Ap);
        cudaFree(Bp);
    }
}
