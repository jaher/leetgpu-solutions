// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Dequantize X (M,N) fp32 with per-tile scales S (TILE_SIZE x TILE_SIZE grid):
// Y[m,n] = X[m,n] * S[m/TILE_SIZE][n/TILE_SIZE].
// Perf: 8192x8192, T=128 (64M outputs, 4096 scales).
//
// Bulk + tail (T59): the float4 path ALWAYS runs over the first N/4*4
// columns of every row when N % 4 == 0 (row bases 16B-aligned). Within one
// float4 group the scale is CONSTANT only when TILE_SIZE % 4 == 0 (the
// fast single-scale load); otherwise each of the 4 components gathers its
// own scale scalar-ly (4 tiny S lookups vs one) — the vectorized X/Y
// streams are kept either way (N % 4 == 0 leaves no column tail). The old
// `N % 4 == 0 && TILE_SIZE % 4 == 0` gate downgraded the ENTIRE matrix to
// scalar whenever TILE_SIZE % 4 != 0 (e.g. the spec's T=4/T=2 shapes) even
// though 3 of 4 memory streams were vectorizable.
__global__ void dequant_float4_kernel(const float4* X, const float* S, float4* Y, int M, int N4,
                                      int T, int s_cols, int uniform_scale) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * N4;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int m = idx / N4;
        int n4 = idx % N4;         // float4 column group
        float4 x = X[idx];
        float4 r;
        if (uniform_scale) {
            float scale = S[(size_t)(m / T) * s_cols + (n4 * 4) / T];
            r = make_float4(x.x * scale, x.y * scale, x.z * scale, x.w * scale);
        } else {
            // TILE_SIZE % 4 != 0: the group may straddle a scale boundary —
            // per-component scale gather (same T/tile arithmetic as the
            // scalar kernel)
            int n0 = n4 * 4;
            r.x = x.x * S[(size_t)(m / T) * s_cols + n0 / T];
            r.y = x.y * S[(size_t)(m / T) * s_cols + (n0 + 1) / T];
            r.z = x.z * S[(size_t)(m / T) * s_cols + (n0 + 2) / T];
            r.w = x.w * S[(size_t)(m / T) * s_cols + (n0 + 3) / T];
        }
        Y[idx] = r;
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
    if (N % 4 == 0) {
        int N4 = N / 4;
        long long total = (long long)M * N4;
        int blocks = (int)((total + 255) / 256);
        if (blocks > 1024) blocks = 1024;
        dequant_float4_kernel<<<blocks, 256>>>((const float4*)X, S, (float4*)Y, M, N4,
                                               TILE_SIZE, s_cols, (TILE_SIZE % 4 == 0) ? 1 : 0);
    } else {
        // N % 4 != 0: row bases misaligned, float4 stores would fault —
        // alignment fallback to the scalar kernel
        long long total = (long long)M * N;
        int blocks = (int)((total + 255) / 256);
        if (blocks > 1024) blocks = 1024;
        dequant_scalar_kernel<<<blocks, 256>>>(X, S, Y, M, N, TILE_SIZE, s_cols);
    }
    cudaDeviceSynchronize();
}
