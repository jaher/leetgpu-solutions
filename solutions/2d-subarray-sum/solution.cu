#include <cuda_runtime.h>

// 2D subarray sum (LeetGPU #48): sum of input[S_ROW..E_ROW][S_COL..E_COL],
// int32, row-major. One warp per row of the subarray; coalesced column
// reads, warp-shuffle reduce, warp-leader atomicAdd.
__global__ void subarray_sum_2d_kernel(const int* input, int* output, int M, int S_ROW,
                                       int E_ROW, int S_COL, int E_COL) {
    int row = S_ROW + blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row > E_ROW) return;
    int lane = threadIdx.x & 31;
    const int* r = input + (size_t)row * M + S_COL;
    int count = 0;
    for (int c = lane; c <= E_COL - S_COL; c += 32) count += r[c];
    for (int off = 16; off > 0; off >>= 1) count += __shfl_down_sync(0xffffffffu, count, off);
    if (lane == 0) atomicAdd(output, count);
}

// input, output are device pointers. Platform zeroes output.
extern "C" void solve(const int* input, int* output, int N, int M, int S_ROW, int E_ROW,
                      int S_COL, int E_COL) {
    (void)N;
    int rows = E_ROW - S_ROW + 1;
    int warps_per_block = 8;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    subarray_sum_2d_kernel<<<blocks, warps_per_block * 32>>>(input, output, M, S_ROW, E_ROW,
                                                             S_COL, E_COL);
    cudaDeviceSynchronize();
}
