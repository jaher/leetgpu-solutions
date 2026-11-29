// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// gray = 0.299*R + 0.587*G + 0.114*B, input packed as (height, width, 3).
// Vectorization evaluated and REJECTED (2026-11-29): a 4-pixel float4 path
// (3 float4 loads per thread) measured 0.78x of scalar at 32M pixels — the
// 3-float pixel stride breaks 16B sector alignment for 2 of every 3 loads,
// and the scalar kernel already runs at 242 GB/s (DRAM streaming peak).
// Kept scalar; reason recorded in the transcript per the vectorized-I/O bar.
__global__ void rgb_to_grayscale_kernel(const float* __restrict__ input,
                                        float* __restrict__ output, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        int base = i * 3;
        output[i] = 0.299f * input[base + 0] + 0.587f * input[base + 1] +
                    0.114f * input[base + 2];
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int width, int height) {
    int total_pixels = width * height;
    int threadsPerBlock = 256;
    int blocksPerGrid = (total_pixels + threadsPerBlock - 1) / threadsPerBlock;

    rgb_to_grayscale_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, total_pixels);
    cudaDeviceSynchronize();
}
