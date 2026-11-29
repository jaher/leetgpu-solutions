// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Gaussian blur (LeetGPU #28): conv2d with SAME padding (k//2), single
// channel, arbitrary kernel values. Perf: 512×512, 7×7 kernel.
// Same structure as the 2d-convolution winner with the padding flip:
// output[r,c] = sum_{i,j} input[r + i - ph, c + j - pw] * kernel[i,j]
// with out-of-bounds contributing zero.
__global__ void blur_kernel(const float* input, const float* kernel, float* output, int H, int W,
                            int kh, int kw) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= H || c >= W) return;
    int ph = kh / 2, pw = kw / 2;
    float acc = 0.0f;
    for (int i = 0; i < kh; i++) {
        int y = r + i - ph;
        if (y < 0 || y >= H) continue;
        const float* in_row = input + (size_t)y * W;
        const float* k_row = kernel + (size_t)i * kw;
        for (int j = 0; j < kw; j++) {
            int x = c + j - pw;
            if (x < 0 || x >= W) continue;
            acc += in_row[x] * k_row[j];
        }
    }
    output[(size_t)r * W + c] = acc;
}

// input, kernel, output are device pointers
extern "C" void solve(const float* input, const float* kernel, float* output, int input_rows,
                      int input_cols, int kernel_rows, int kernel_cols) {
    dim3 block(16, 16);
    dim3 grid((input_cols + 15) / 16, (input_rows + 15) / 16);
    blur_kernel<<<grid, block>>>(input, kernel, output, input_rows, input_cols, kernel_rows,
                                 kernel_cols);
    cudaDeviceSynchronize();
}
