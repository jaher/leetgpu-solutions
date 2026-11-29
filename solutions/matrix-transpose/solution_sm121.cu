#include <cuda_runtime.h>

// output[j,i] = input[i,j]; input is rows x cols, output is cols x rows (row-major)
__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    __shared__ float tile[16][16 + 1];  // +1 padding avoids bank conflicts
    int x = blockIdx.x * 16 + threadIdx.x;  // col index into input
    int y = blockIdx.y * 16 + threadIdx.y;  // row index into input
    if (x < cols && y < rows) tile[threadIdx.y][threadIdx.x] = input[y * cols + x];
    __syncthreads();
    // transposed position: output[x, y] = tile[threadIdx.x][threadIdx.y]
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
