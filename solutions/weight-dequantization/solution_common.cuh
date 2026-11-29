// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Weight dequantization (LeetGPU #64): Y[m,n] = X[m,n] * S[m/T, n/T]
// where T = TILE_SIZE and S has ceil(M/T) x ceil(N/T) tiles.
// Perf: 8192x8192, T=128 (64M outputs, 4096 scales).
// Design: float4 vectorized output (N=8192 divisible by 4); the scale for a
// float4 group is constant (same n/T for the whole group when T % 4 == 0,
// which holds for the spec'd T=128; T<4 falls back to a scalar kernel).
__global__ void dequant_float4_kernel(const float4* X, const float* S, float4* Y, int M, int N4,
                                      int T, int s_cols) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * N4;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int m = idx / N4;
        int n4 = idx % N4;         // float4 column group
        float scale = S[(size_t)(m / T) * s_cols + (n4 * 4) / T];
        float4 x = X[idx];
        Y[idx] = make_float4(x.x * scale, x.y * scale, x.z * scale, x.w * scale);
    }
}

__global__ void dequant_scalar_kernel(const float* X, const float* S, float* Y, int M, int N,
                                      int T, int s_cols) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * N;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int m = idx / N;
        int n = idx % N;
        Y[idx] = X[idx] * S[(size_t)(m / T) * s_cols + n / T];
    }
}

// X, S, Y are device pointers
extern "C" void solve(const float* X, const float* S, float* Y, int M, int N, int TILE_SIZE) {
    int s_rows = (M + TILE_SIZE - 1) / TILE_SIZE;
    int s_cols = (N + TILE_SIZE - 1) / TILE_SIZE;
    if (N % 4 == 0 && TILE_SIZE % 4 == 0) {
        int N4 = N / 4;
        long long total = (long long)M * N4;
        int blocks = (int)((total + 255) / 256);
        if (blocks > 1024) blocks = 1024;
        dequant_float4_kernel<<<blocks, 256>>>((const float4*)X, S, (float4*)Y, M, N4, TILE_SIZE,
                                               s_cols);
    } else {
        long long total = (long long)M * N;
        int blocks = (int)((total + 255) / 256);
        if (blocks > 1024) blocks = 1024;
        dequant_scalar_kernel<<<blocks, 256>>>(X, S, Y, M, N, TILE_SIZE, s_cols);
    }
    cudaDeviceSynchronize();
}
