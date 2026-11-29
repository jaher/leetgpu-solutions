// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// 2D cross-correlation (valid, stride 1):
// output[r,c] = sum_i sum_j input[r+i, c+j] * kernel[i,j]
// output is (input_rows-kernel_rows+1) x (input_cols-kernel_cols+1)
__global__ void conv2d_kernel(const float* input, const float* kernel, float* output,
                              int input_rows, int input_cols, int kernel_rows,
                              int kernel_cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int out_cols = input_cols - kernel_cols + 1;
    int out_rows = input_rows - kernel_rows + 1;
    if (r >= out_rows || c >= out_cols) return;

    float acc = 0.0f;
    for (int i = 0; i < kernel_rows; i++) {
        const float* in_row = input + (size_t)(r + i) * input_cols + c;
        const float* k_row = kernel + (size_t)i * kernel_cols;
        for (int j = 0; j < kernel_cols; j++) acc += in_row[j] * k_row[j];
    }
    output[(size_t)r * out_cols + c] = acc;
}

// input, kernel, output are device pointers
extern "C" void solve(const float* input, const float* kernel, float* output, int input_rows,
                      int input_cols, int kernel_rows, int kernel_cols) {
    int out_rows = input_rows - kernel_rows + 1;
    int out_cols = input_cols - kernel_cols + 1;
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((out_cols + 15) / 16, (out_rows + 15) / 16);
    conv2d_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, kernel, output, input_rows,
                                                      input_cols, kernel_rows, kernel_cols);
    cudaDeviceSynchronize();
}
