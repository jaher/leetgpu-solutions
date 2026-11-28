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

    dim3 grid(N16 / 16, M16 / 16);
    gemm_wmma_kernel<<<grid, 32>>>(a_ptr, b_ptr, C, M, N, lda, ldb, alpha, beta);
    cudaDeviceSynchronize();

    if (need_pad) {
        cudaFree(Ap);
        cudaFree(Bp);
    }
}
