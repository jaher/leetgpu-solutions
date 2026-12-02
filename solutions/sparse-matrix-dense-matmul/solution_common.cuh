// Sparse-matrix x dense-matrix (LeetGPU #75, medium): C = A·B where A (M x N) is a
// DENSE row-major matrix that happens to be 60-70% zeros (nnz is informational).
// Perf shape M=4096, N=2048, K=512.
//
// Design: dense regblock SGEMM. Two sparse-aware structures were built and measured
// FIRST — a block-per-row cooperative rank-1 kernel (7.09 ms, 0.40 TFLOPS effective
// on the 2.84 GFLOP sparse work) and a warp-per-row ballot kernel (39 ms, plus a
// correctness bug at K=32) — both lose to the plain dense GEMM: at 33% density the
// dense 8.6 GFLOP run at ~5 TFLOPS (~1.7 ms) beats irregular-access sparse paths,
// and the regblock writes every C element (no zero-init concern). The dense kernel
// ships; the sparse experiments are documented in the transcript.
#include <cuda_runtime.h>

#define BM 64
#define BN 64
#define BK 16
#define RT 4

__global__ void __launch_bounds__(256)
mm_regblock_kernel(const float* __restrict__ A, const float* __restrict__ B,
                   float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[BK][BM + 1];
    __shared__ float Bs[BK][BN + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int nth = blockDim.x * blockDim.y;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;
    float acc[RT][RT];
    #pragma unroll
    for (int i = 0; i < RT; i++)
        #pragma unroll
        for (int j = 0; j < RT; j++) acc[i][j] = 0.0f;
    // M02: float4 staging when 16B-aligned (N%4==0 covers A rows; K%4==0 the
    // B rows); also switches the A index to k-fast per thread so consecutive
    // threads read consecutive floats (the old m-fast order strided by N).
    const bool vec_ok = ((N & 3) == 0) && ((K & 3) == 0);
    for (int k0 = 0; k0 < N; k0 += BK) {
        if (vec_ok) {
            const float4* a4 = (const float4*)A;
            const int bk4 = BK / 4;
            for (int idx = tid; idx < BM * bk4; idx += nth) {
                int m = idx % BM, k4 = idx / BM;
                int gm = row0 + m, gk = k0 + k4 * 4;
                bool in = (gm < M) && (gk + 4 <= N);
                float4 v = in ? a4[(size_t)gm * (N / 4) + (gk / 4)]
                              : make_float4(0.f, 0.f, 0.f, 0.f);
                As[k4 * 4 + 0][m] = v.x;
                As[k4 * 4 + 1][m] = v.y;
                As[k4 * 4 + 2][m] = v.z;
                As[k4 * 4 + 3][m] = v.w;
            }
            // B stays scalar: its float4 runs along gn (row stride K),
            // and Bs's +1-padded rows break 16B alignment for float4 stores.
            for (int idx = tid; idx < BN * BK; idx += nth) {
                int n = idx % BN, k = idx / BN;
                int gn = col0 + n, gk = k0 + k;
                Bs[k][n] = (gn < K && gk < N) ? B[(size_t)gk * K + gn] : 0.0f;
            }
        } else {
        for (int idx = tid; idx < BM * BK; idx += nth) {
            int m = idx % BM, k = idx / BM;
            int gm = row0 + m, gk = k0 + k;
            As[k][m] = (gm < M && gk < N) ? A[(size_t)gm * N + gk] : 0.0f;
        }
        for (int idx = tid; idx < BN * BK; idx += nth) {
            int n = idx % BN, k = idx / BN;
            int gn = col0 + n, gk = k0 + k;
            Bs[k][n] = (gn < K && gk < N) ? B[(size_t)gk * K + gn] : 0.0f;
        }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            float ar[RT], br[RT];
            #pragma unroll
            for (int i = 0; i < RT; i++) ar[i] = As[kk][ty * RT + i];
            #pragma unroll
            for (int j = 0; j < RT; j++) br[j] = Bs[kk][tx * RT + j];
            #pragma unroll
            for (int i = 0; i < RT; i++)
                #pragma unroll
                for (int j = 0; j < RT; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < RT; i++) {
        int gm = row0 + ty * RT + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < RT; j++) {
            int gn = col0 + tx * RT + j;
            if (gn < K) C[(size_t)gm * K + gn] = acc[i][j];
        }
    }
}

// A, B, C are device pointers
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K, int nnz) {
    dim3 block(16, 16);
    dim3 grid((K + BN - 1) / BN, (M + BM - 1) / BM);
    mm_regblock_kernel<<<grid, block>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
