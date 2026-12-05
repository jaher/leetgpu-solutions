// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Matrix power (LeetGPU #37): output = input^P for an N x N fp32 matrix,
// P >= 1. Perf: N=512, P=3.
//
// Design: binary exponentiation with repeated GEMMs. Each multiply is a
// register-blocked shared-memory GEMM (the fp32 batched-matmul winner —
// 32x32 tiles, 4x4 register blocking; tensor cores rejected on precision,
// see solutions/batched-matrix-multiplication/transcript.md).
// P=3 → 2 multiplies (A²=A·A, A³=A²·A). Scratch ping-pongs between two
// buffers.
#define TILE 32
#define RB 4

__global__ void matmul_kernel(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE], Bs[TILE][TILE];
    int block_m = blockIdx.y * TILE, block_n = blockIdx.x * TILE;
    int tx = threadIdx.x, ty = threadIdx.y;
    float acc[RB][RB];
#pragma unroll
    for (int i = 0; i < RB; i++)
#pragma unroll
        for (int j = 0; j < RB; j++) acc[i][j] = 0.0f;

    int num_tiles = (N + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; t++) {
#pragma unroll
        for (int i = 0; i < RB; i++) {
            int row = block_m + ty * RB + i, col = t * TILE + tx * RB;
#pragma unroll
            for (int j = 0; j < RB; j++)
                As[ty * RB + i][tx * RB + j] =
                    (row < N && col + j < N) ? A[(size_t)row * N + col + j] : 0.0f;
            int r2 = t * TILE + ty * RB + i, c2 = block_n + tx * RB;
#pragma unroll
            for (int j = 0; j < RB; j++)
                Bs[ty * RB + i][tx * RB + j] =
                    (r2 < N && c2 + j < N) ? B[(size_t)r2 * N + c2 + j] : 0.0f;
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
            if (r < N && c < N) C[(size_t)r * N + c] = acc[i][j];
        }
}

// device-side identity init (replaces the host malloc + sync H2D copy)
__global__ void mp_identity_kernel(float* m, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N * N) m[i] = (i / N == i % N) ? 1.0f : 0.0f;
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N, int P) {
    size_t bytes = (size_t)N * N * sizeof(float);
    // cur/next/base cached across calls (workspace-caching pattern; at
    // 0.64 ms total the three per-call cudaMalloc/Free pairs plus the
    // host-built identity H2D copy were a large fraction)
    static float* ws = nullptr;   // [cur | next | base]
    static size_t cap = 0;
    if (cap < bytes * 3) {
        if (ws) cudaFree(ws);
        cudaMalloc(&ws, bytes * 3);
        cap = bytes * 3;
    }
    float* cur = ws;
    float* next = ws + (size_t)N * N;
    float* base = next + (size_t)N * N;
    mp_identity_kernel<<<(N * N + 255) / 256, 256>>>(cur, N);
    cudaMemcpy(base, input, bytes, cudaMemcpyDeviceToDevice);

    int p = P;
    // standard binary exponentiation: result=I; while p: if p&1 result*=base; base*=base; p>>=1
    while (p > 0) {
        if (p & 1) {
            dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
            dim3 block(TILE / RB, TILE / RB);
            matmul_kernel<<<grid, block>>>(cur, base, next, N);
            cudaDeviceSynchronize();
            float* t = cur; cur = next; next = t;
        }
        p >>= 1;
        if (p > 0) {
            dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
            dim3 block(TILE / RB, TILE / RB);
            matmul_kernel<<<grid, block>>>(base, base, next, N);
            cudaDeviceSynchronize();
            float* t = base; base = next; next = t;
        }
    }

    cudaMemcpy(output, cur, bytes, cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();
}
