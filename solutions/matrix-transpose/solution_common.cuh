// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <stdint.h>

// output[j,i] = input[i,j]; input is rows x cols, output is cols x rows (row-major).
__global__ void matrix_transpose_kernel(const float* __restrict__ input,
                                        float* __restrict__ output, int rows, int cols) {
    __shared__ float tile[16][16 + 1];  // +1 padding avoids bank conflicts
    int x = blockIdx.x * 16 + threadIdx.x;  // col index into input
    int y = blockIdx.y * 16 + threadIdx.y;  // row index into input
    if (x < cols && y < rows) tile[threadIdx.y][threadIdx.x] = input[y * cols + x];
    __syncthreads();
    x = blockIdx.y * 16 + threadIdx.x;  // col index into output (= row of input)
    y = blockIdx.x * 16 + threadIdx.y;  // row index into output (= col of input)
    if (x < rows && y < cols) output[y * rows + x] = tile[threadIdx.x][threadIdx.y];
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (rows + threadsPerBlock.y - 1) / threadsPerBlock.y);
    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
