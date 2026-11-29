// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Matrix multiplication (LeetGPU #2, easy): C(M,K) = A(M,N) * B(N,K), fp32 row-major.
// GB10 path — Modular-ladder "coalesced + regblock + smem + swizzle" (M02/M09/M10/M11):
//   64x64 block tile, 4x4 register micro-tile per thread (16 accumulators, M09),
//   A staged transposed and B staged in padded smem tiles ([BK][X+1] — the +1
//   pads rows to 17 floats so consecutive rows hit different bank phases, M10),
//   bounds-checked edges for arbitrary M/N/K.
#define BM 64
#define BN 64
#define BK 16
#define RT 4   // register micro-tile edge: 4x4 per thread

__global__ void __launch_bounds__(256)
matmul_regblock_kernel(const float* __restrict__ A, const float* __restrict__ B,
                       float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[BK][BM + 1];   // A^T tile: As[k][m]
    __shared__ float Bs[BK][BN + 1];   // B tile:    Bs[k][n]

    const int tx = threadIdx.x, ty = threadIdx.y;    // 16x16 threads
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int nth = blockDim.x * blockDim.y;         // 256

    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    float acc[RT][RT];
    #pragma unroll
    for (int i = 0; i < RT; i++)
        #pragma unroll
        for (int j = 0; j < RT; j++) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < N; k0 += BK) {
        // stage A^T: As[k][m] = A[row0+m][k0+k]
        for (int idx = tid; idx < BM * BK; idx += nth) {
            int m = idx % BM, k = idx / BM;
            int gm = row0 + m, gk = k0 + k;
            As[k][m] = (gm < M && gk < N) ? A[(size_t)gm * N + gk] : 0.0f;
        }
        // stage B: Bs[k][n] = B[k0+k][col0+n]
        for (int idx = tid; idx < BN * BK; idx += nth) {
            int n = idx % BN, k = idx / BN;
            int gn = col0 + n, gk = k0 + k;
            Bs[k][n] = (gn < K && gk < N) ? B[(size_t)gk * K + gn] : 0.0f;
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

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((K + BN - 1) / BN, (M + BM - 1) / BM);
    matmul_regblock_kernel<<<grid, block>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
