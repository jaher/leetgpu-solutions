// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Batched matmul: C[b] = A[b](M,K) * B[b](K,N), fp32, row-major.
// Perf shape 32x256x256x256 (67M MACs per batch). Approach: WMMA tensor
// cores per batch (fp16 path is for the fp16 variant; here fp32 tensors —
// WMMA fp32 requires tf32 which loses precision vs the 1e-5 tolerance, so we
// use the register-blocked fp32 kernel instead; see transcript).
//
// Chosen design: 32x32 shared-memory tiles with 4x4 register blocking per
// thread (16x16-thread blocks cover a 64x64 tile region with 4x4 blocks of
// output each). Grid-stride over BATCH so any batch count maps cleanly.
#define TILE 32
#define RB 4

__global__ void bmm_kernel(const float* A, const float* B, float* C, int BATCH, int M, int N,
                           int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int block_m = blockIdx.y * TILE;   // tile row within M
    int block_n = blockIdx.z * TILE;   // tile col within N
    int batch = blockIdx.x;            // one block covers one batch (grid.x = BATCH)
    if (batch >= BATCH) return;

    int tx = threadIdx.x, ty = threadIdx.y;  // 0..TILE/RB
    float acc[RB][RB];
#pragma unroll
    for (int i = 0; i < RB; i++)
#pragma unroll
        for (int j = 0; j < RB; j++) acc[i][j] = 0.0f;

    int num_tiles = (K + TILE - 1) / TILE;
    const float* Ab = A + (size_t)batch * M * K;
    const float* Bb = B + (size_t)batch * K * N;
    float* Cb = C + (size_t)batch * M * N;

    for (int t = 0; t < num_tiles; t++) {
        // cooperative load: each thread loads RB elements of As and Bs
#pragma unroll
        for (int i = 0; i < RB; i++) {
            int row = block_m + ty * RB + i;
            int col = t * TILE + tx * RB;
#pragma unroll
            for (int j = 0; j < RB; j++)
                As[ty * RB + i][tx * RB + j] =
                    (row < M && col + j < K) ? Ab[(size_t)row * K + col + j] : 0.0f;
            int r2 = t * TILE + ty * RB + i;
            int c2 = block_n + tx * RB;
#pragma unroll
            for (int j = 0; j < RB; j++)
                Bs[ty * RB + i][tx * RB + j] =
                    (r2 < K && c2 + j < N) ? Bb[(size_t)(r2) * N + c2 + j] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < TILE; kk++) {
            float a_reg[RB], b_reg[RB];
#pragma unroll
            for (int i = 0; i < RB; i++) a_reg[i] = As[ty * RB + i][kk];
#pragma unroll
            for (int j = 0; j < RB; j++) b_reg[j] = Bs[kk][tx * RB + j];
#pragma unroll
            for (int i = 0; i < RB; i++)
#pragma unroll
                for (int j = 0; j < RB; j++) acc[i][j] += a_reg[i] * b_reg[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RB; i++)
#pragma unroll
        for (int j = 0; j < RB; j++) {
            int r = block_m + ty * RB + i, c = block_n + tx * RB + j;
            if (r < M && c < N) Cb[(size_t)r * N + c] = acc[i][j];
        }
}

// A, B, C are device pointers
extern "C" void solve(const float* A, const float* B, float* C, int BATCH, int M, int N, int K) {
    dim3 grid(BATCH, (M + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    dim3 block(TILE / RB, TILE / RB);  // 8x8 threads, each doing 4x4 outputs
    bmm_kernel<<<grid, block>>>(A, B, C, BATCH, M, N, K);
    cudaDeviceSynchronize();
}
