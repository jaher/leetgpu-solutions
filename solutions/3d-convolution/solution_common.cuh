// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// 3D cross-correlation (valid, stride 1):
// output[z,y,x] = sum_dz sum_dy sum_dx input[z+dz, y+dy, x+dx] * kernel[dz,dy,dx]
// input layout: depth-major (depth, rows, cols)
__global__ void conv3d_kernel(const float* input, const float* kernel, float* output,
                              int input_depth, int input_rows, int input_cols,
                              int kernel_depth, int kernel_rows, int kernel_cols) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    int out_cols = input_cols - kernel_cols + 1;
    int out_rows = input_rows - kernel_rows + 1;
    int out_depth = input_depth - kernel_depth + 1;
    if (x >= out_cols || y >= out_rows || z >= out_depth) return;

    float acc = 0.0f;
    for (int dz = 0; dz < kernel_depth; dz++) {
        const float* in_z = input + (size_t)(z + dz) * input_rows * input_cols +
                            (size_t)(y) * input_cols + x;
        const float* k_z = kernel + (size_t)dz * kernel_rows * kernel_cols;
        for (int dy = 0; dy < kernel_rows; dy++) {
            const float* in_row = in_z + (size_t)dy * input_cols;
            const float* k_row = k_z + (size_t)dy * kernel_cols;
            for (int dx = 0; dx < kernel_cols; dx++) acc += in_row[dx] * k_row[dx];
        }
    }
    output[((size_t)z * out_rows + y) * out_cols + x] = acc;
}

// input, kernel, output are device pointers
extern "C" void solve(const float* input, const float* kernel, float* output, int input_depth,
                      int input_rows, int input_cols, int kernel_depth, int kernel_rows,
                      int kernel_cols) {
    int out_cols = input_cols - kernel_cols + 1;
    int out_rows = input_rows - kernel_rows + 1;
    int out_depth = input_depth - kernel_depth + 1;
    dim3 threadsPerBlock(8, 8, 4);
    dim3 blocksPerGrid((out_cols + 7) / 8, (out_rows + 7) / 8, (out_depth + 3) / 4);
    conv3d_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, kernel, output, input_depth,
                                                      input_rows, input_cols, kernel_depth,
                                                      kernel_rows, kernel_cols);
    cudaDeviceSynchronize();
}
