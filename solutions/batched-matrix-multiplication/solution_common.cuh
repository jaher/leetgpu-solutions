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
    // M10: +4 padded rows keep 16B alignment for the float4 stores while
    // breaking the power-of-two row stride that causes bank conflicts.
    __shared__ float As[TILE][TILE + 4];
    __shared__ float Bs[TILE][TILE + 4];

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

    // M02: when the tile slice is 16B-aligned and full (K%4==0, N%4==0,
    // TILE%4==0 always), stage with float4 loads/stores — one 16B transaction
    // per thread instead of four scalar ones.
    const bool vec_ok = ((K & 3) == 0) && ((N & 3) == 0);
    for (int t = 0; t < num_tiles; t++) {
        if (vec_ok) {
            const int t4 = TILE / 4;   // float4s per tile row
            // linear index over TILE rows x t4 float4s = 256 float4 slots;
            // 64 threads -> 4 each
            const int nslots = TILE * t4;
            const float4* a4 = (const float4*)Ab;
            const float4* b4 = (const float4*)Bb;
            for (int idx = tx + ty * (TILE / RB); idx < nslots; idx += (TILE / RB) * (TILE / RB)) {
                int r = idx / t4, f4 = idx % t4;
                int grow_a = block_m + r, gcol_a = t * TILE + f4 * 4;
                bool in_a = (grow_a < M) && (gcol_a + 4 <= K);
                float4 za = in_a ? a4[(size_t)grow_a * (K / 4) + (gcol_a / 4)]
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
                *(float4*)&As[r][f4 * 4] = za;
                int grow_b = t * TILE + r, gcol_b = block_n + f4 * 4;
                bool in_b = (grow_b < K) && (gcol_b + 4 <= N);
                float4 zb = in_b ? b4[(size_t)grow_b * (N / 4) + (gcol_b / 4)]
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
                *(float4*)&Bs[r][f4 * 4] = zb;
            }
        } else {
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

// ---- 64x64-tile fast path (round-3 sweep winner: 0.1171 vs 0.1314 ms at
// the perf shape, 9170 vs 8172 GFLOPS) — 256-thread blocks, float4
// staging, +4-padded smem rows (16B-safe) ----
__global__ void __launch_bounds__(256)
bmm_kernel_64(const float* A, const float* B, float* C, int BATCH, int M, int N, int K) {
    __shared__ float As[64][64 + 4];
    __shared__ float Bs[64][64 + 4];
    int block_m = blockIdx.y * 64;
    int block_n = blockIdx.z * 64;
    int batch = blockIdx.x;
    if (batch >= BATCH) return;
    int tx = threadIdx.x, ty = threadIdx.y;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    int num_tiles = (K + 64 - 1) / 64;
    const float* Ab = A + (size_t)batch * M * K;
    const float* Bb = B + (size_t)batch * K * N;
    float* Cb = C + (size_t)batch * M * N;
    const bool vec_ok = ((K & 3) == 0) && ((N & 3) == 0);
    for (int t = 0; t < num_tiles; t++) {
        if (vec_ok) {
            const int t4 = 16;
            const float4* a4 = (const float4*)Ab;
            const float4* b4 = (const float4*)Bb;
            for (int idx = tx + ty * 16; idx < 64 * t4; idx += 256) {
                int r = idx / t4, f4 = idx % t4;
                int grow_a = block_m + r, gcol_a = t * 64 + f4 * 4;
                bool in_a = (grow_a < M) && (gcol_a + 4 <= K);
                float4 za = in_a ? a4[(size_t)grow_a * (K / 4) + (gcol_a / 4)]
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
                *(float4*)&As[r][f4 * 4] = za;
                int grow_b = t * 64 + r, gcol_b = block_n + f4 * 4;
                bool in_b = (grow_b < K) && (gcol_b + 4 <= N);
                float4 zb = in_b ? b4[(size_t)grow_b * (N / 4) + (gcol_b / 4)]
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
                *(float4*)&Bs[r][f4 * 4] = zb;
            }
        } else {
            for (int idx = tx + ty * 16; idx < 64 * 64; idx += 256) {
                int r = idx / 64, c = idx % 64;
                int grow_a = block_m + r, gcol_a = t * 64 + c;
                As[r][c] = (grow_a < M && gcol_a < K) ? Ab[(size_t)grow_a * K + gcol_a] : 0.0f;
                int grow_b = t * 64 + r, gcol_b = block_n + c;
                Bs[r][c] = (grow_b < K && gcol_b < N) ? Bb[(size_t)grow_b * N + gcol_b] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 64; kk++) {
            float a_reg[4], b_reg[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) a_reg[i] = As[ty * 4 + i][kk];
            #pragma unroll
            for (int j = 0; j < 4; j++) b_reg[j] = Bs[kk][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a_reg[i] * b_reg[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int r = block_m + ty * 4 + i, c = block_n + tx * 4 + j;
            if (r < M && c < N) Cb[(size_t)r * N + c] = acc[i][j];
        }
}

// A, B, C are device pointers
extern "C" void solve(const float* A, const float* B, float* C, int BATCH, int M, int N, int K) {
    // 64x64 fast path when the dims divide cleanly (perf shape 256^3 does)
    if ((M % 64 == 0) && (N % 64 == 0) && (K % 64 == 0)) {
        bmm_kernel_64<<<dim3(BATCH, M / 64, N / 64), dim3(16, 16)>>>(A, B, C, BATCH, M, N, K);
        cudaDeviceSynchronize();
        return;
    }
    // 32x32 path for dims divisible by 32 (the round-2 float4+pad kernel)
    if ((M % 32 == 0) && (N % 32 == 0) && (K % 32 == 0)) {
        dim3 grid(BATCH, (M + TILE - 1) / TILE, (N + TILE - 1) / TILE);
        dim3 block(TILE / RB, TILE / RB);
        bmm_kernel<<<grid, block>>>(A, B, C, BATCH, M, N, K);
        cudaDeviceSynchronize();
        return;
    }
    // generic scalar path for prime/odd shapes (edge suite: K=1, primes)
    dim3 grid(BATCH, (M + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    dim3 block(TILE / RB, TILE / RB);
    bmm_kernel<<<grid, block>>>(A, B, C, BATCH, M, N, K);
    cudaDeviceSynchronize();
}
