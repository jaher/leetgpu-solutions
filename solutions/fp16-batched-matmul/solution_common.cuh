// Arch-independent implementation: the WMMA path here compiles and runs on
// sm_90, sm_100 and sm_121 alike (wmma is the portable tensor-core API; the
// per-arch wgmma/tcgen05 upgrade is blocked by the CUDA 13.0 toolchain —
// see solutions/gemm/transcript.md). Each per-arch file includes this header
// and is compiled only for its own target.
// FP16 Batched Matrix Multiplication (LeetGPU #57, medium).
//
// C[b] = A[b](M,K) * B[b](K,N), fp16 in/out, fp32 accumulation (spec:
// reference does torch.bmm in fp32 then casts to fp16; tol 0.05).
// Perf shape BATCH=32, M=N=K=256.
//
// Hybrid design (variant numbers in transcript.md):
//  - Fast path (M,N,K all multiples of 16): WMMA 16x16x16 fragments, fp32
//    accumulators, block tile 32x32 via a 2x2 warp grid. Tensor cores are
//    ~5x the scalar path at the perf shape.
//  - Fallback (any M/N/K < 16 or non-multiples): scalar kernel, fp32 acc,
//    one thread per output. The upstream functional tests include tiny
//    shapes (2x2x3, 4x3x2, 8x6x4) where fragment overhead dominates anyway.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

#define WARP_M 2
#define WARP_N 2

__global__ void bmm_wmma_kernel(const half* A, const half* B, half* C, int BATCH, int M, int N,
                                int K) {
    int batch = blockIdx.x;
    int tile_m0 = blockIdx.y * (16 * WARP_M);
    int tile_n0 = blockIdx.z * (16 * WARP_N);

    int warp = threadIdx.x / 32;
    int warp_m = warp / WARP_N;
    int warp_n = warp % WARP_N;

    int tile_m = tile_m0 + warp_m * 16;
    int tile_n = tile_n0 + warp_n * 16;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    const half* Ab = A + (size_t)batch * M * K;
    const half* Bb = B + (size_t)batch * K * N;

    for (int k0 = 0; k0 < K; k0 += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
        wmma::load_matrix_sync(a_frag, Ab + (size_t)tile_m * K + k0, K);
        wmma::load_matrix_sync(b_frag, Bb + (size_t)k0 * N + tile_n, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    size_t c_off = (size_t)batch * M * N;
    // fragment element order is per-thread opaque: stage through shared
    // memory with store_matrix_sync, then write out (see transcript)
    __shared__ float smem_c[WARP_M * 16][WARP_N * 16];
    wmma::store_matrix_sync(&smem_c[warp_m * 16][warp_n * 16], c_frag, WARP_N * 16,
                            wmma::mem_row_major);
    __syncthreads();
    int tid_in_warp = threadIdx.x % 32;
    for (int idx = tid_in_warp; idx < 16 * 16 * WARP_M * WARP_N; idx += 32) {
        int r = idx / (16 * WARP_N);
        int c = idx % (16 * WARP_N);
        if (tile_m0 + r < M && tile_n0 + c < N)
            C[c_off + (size_t)(tile_m0 + r) * N + tile_n0 + c] =
                __float2half(smem_c[r][c]);
    }
}

__global__ void bmm_scalar_kernel(const half* A, const half* B, half* C, int BATCH, int M, int N,
                                  int K) {
    // one thread per output element, grid-stride over batch rows
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)BATCH * M * N;
    for (; idx < total; idx += (long long)gridDim.x * blockDim.x) {
        int b = idx / ((long long)M * N);
        int rem = idx % ((long long)M * N);
        int r = rem / N;
        int c = rem % N;
        const half* a = A + ((size_t)b * M + r) * K;
        const half* bcol = B + (size_t)b * K * N + c;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += __half2float(a[k]) * __half2float(bcol[(size_t)k * N]);
        C[idx] = __float2half(acc);
    }
}

// A, B, C are device pointers

// ---- Pipelined variant (per batch): cp.async double-buffered 64x64 tile ----
#define PBM 64
#define PBN 64
#define PBK 32

__global__ void __launch_bounds__(128)
bmm_pipe_kernel(const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C,
                int BATCH, int M, int N, int K) {
    int batch = blockIdx.x;
    extern __shared__ half sm[];
    half* sA[2] = { sm, sm + PBM * PBK };
    half* sB[2] = { sm + 2 * PBM * PBK, sm + 2 * PBM * PBK + PBK * PBN };
    int tid = threadIdx.x;
    int warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    int tm = blockIdx.y * PBM + wm * 32;
    int tn = blockIdx.z * PBN + wn * 32;

    const half* Ab = A + (size_t)batch * M * K;
    const half* Bb = B + (size_t)batch * K * N;
    half* Cb = C + (size_t)batch * M * N;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) wmma::fill_fragment(c[i], 0.0f);

    auto cp16 = [&](void* sp, const void* gp) {
        unsigned ss = (unsigned)__cvta_generic_to_shared(sp);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(ss), "l"(gp));
    };
    auto stage = [&](int s, int k0) {
        for (int idx = tid * 8; idx < PBM * PBK; idx += 128 * 8) {
            int r = idx / PBK, cc = idx % PBK;
            cp16(sA[s] + r * PBK + cc, Ab + (size_t)(blockIdx.y * PBM + r) * K + k0 + cc);
        }
        for (int idx = tid * 8; idx < PBK * PBN; idx += 128 * 8) {
            int r = idx / PBN, cc = idx % PBN;
            cp16(sB[s] + r * PBN + cc, Bb + (size_t)(k0 + r) * N + blockIdx.z * PBN + cc);
        }
        asm volatile("cp.async.commit_group;\n");
    };
    stage(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    int nstages = K / PBK;
    for (int t = 0; t < nstages; t++) {
        int s = t & 1;
        bool prefetched = (t + 1 < nstages);
        if (prefetched) stage(s ^ 1, (t + 1) * PBK);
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
                for (int kk = 0; kk < PBK; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                    wmma::load_matrix_sync(a, sA[s] + (wm * 32 + mi * 16) * PBK + kk, PBK);
                    wmma::load_matrix_sync(b, sB[s] + kk * PBN + wn * 32 + ni * 16, PBN);
                    wmma::mma_sync(c[mi * 2 + ni], a, b, c[mi * 2 + ni]);
                }
            }
        }
        __syncthreads();
    }
    __shared__ float sc[4][16 * 16];   // per-warp staging (no cross-warp race)
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 2; ni++) {
            wmma::store_matrix_sync(sc[warp], c[mi * 2 + ni], 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = threadIdx.x & 31; idx < 256; idx += 32) {
                int r = tm + mi * 16 + idx / 16, cc = tn + ni * 16 + idx % 16;
                Cb[(size_t)r * N + cc] = __float2half(sc[warp][idx]);
            }
        }
    }
}

extern "C" void solve(const half* A, const half* B, half* C, int BATCH, int M, int N, int K) {
    bool pipe_ok = (M % PBM == 0) && (N % PBN == 0) && (K % PBK == 0);
    if (pipe_ok) {
        // fast path: cp.async double-buffered pipelined WMMA (64x64 tiles per batch)
        int smem = 2 * (PBM * PBK + PBK * PBN) * 2;
        cudaFuncSetAttribute(bmm_pipe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        dim3 pgrid(BATCH, M / PBM, N / PBN);
        bmm_pipe_kernel<<<pgrid, 128, smem>>>(A, B, C, BATCH, M, N, K);
    } else if ((M % 16 == 0) && (N % 16 == 0) && (K % 16 == 0)) {
        dim3 grid(BATCH, (M + 16 * WARP_M - 1) / (16 * WARP_M),
                  (N + 16 * WARP_N - 1) / (16 * WARP_N));
        bmm_wmma_kernel<<<grid, 32 * WARP_M * WARP_N>>>(A, B, C, BATCH, M, N, K);
    } else {
        long long total = (long long)BATCH * M * N;
        int threads = 256;
        long long blocks = (total + threads - 1) / threads;
        if (blocks > 65535 * 16) blocks = 65535 * 16;
        bmm_scalar_kernel<<<(int)blocks, threads>>>(A, B, C, BATCH, M, N, K);
    }
    cudaDeviceSynchronize();
}
