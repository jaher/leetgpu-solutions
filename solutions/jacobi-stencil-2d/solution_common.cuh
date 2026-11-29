// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// 2D Jacobi stencil (LeetGPU #69): one iteration of the 5-point stencil on
// the interior; boundary cells copied unchanged.
//   out[i,j] = 0.25 * (in[i-1,j] + in[i+1,j] + in[i,j-1] + in[i,j+1])
// Perf: 8192×8192. Structure: 16x16 blocks with the input row cached in
// registers via __ldg; boundary threads copy through.
__global__ void jacobi_kernel(const float* __restrict__ input, float* __restrict__ output,
                              int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= rows || c >= cols) return;

    if (r == 0 || r == rows - 1 || c == 0 || c == cols - 1) {
        output[(size_t)r * cols + c] = input[(size_t)r * cols + c];
        return;
    }
    const float* row = input + (size_t)r * cols;
    float sum = __ldg(row + c - 1) + __ldg(row + c + 1) + __ldg(row - cols + c) +
                __ldg(row + cols + c);
    output[(size_t)r * cols + c] = 0.25f * sum;
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 block(16, 16);
    dim3 grid((cols + 15) / 16, (rows + 15) / 16);
    jacobi_kernel<<<grid, block>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
