#include <cuda_runtime.h>

// 3D subarray sum (LeetGPU #49): sum over input[S_DEP..E_DEP][S_ROW..E_ROW]
// [S_COL..E_COL], int32, layout (depth, row, col) row-major.
// One warp per (depth, row) pair; coalesced column reads, shuffle reduce,
// warp-leader atomicAdd. Grid-stride over the depth rows so any depth count
// maps cleanly.
__global__ void subarray_sum_3d_kernel(const int* input, int* output, int M, int K, int S_DEP,
                                       int E_DEP, int S_ROW, int E_ROW, int S_COL, int E_COL) {
    int plane_rows = E_ROW - S_ROW + 1;
    int idx = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int stride = gridDim.x * (blockDim.x / 32);
    int total = (E_DEP - S_DEP + 1) * plane_rows;
    for (int w = idx; w < total; w += stride) {
        int d = w / plane_rows;
        int r = w % plane_rows;
        const int* p = input + ((size_t)(S_DEP + d) * M + (S_ROW + r)) * K + S_COL;
        int lane = threadIdx.x & 31;
        int count = 0;
        for (int c = lane; c <= E_COL - S_COL; c += 32) count += p[c];
        for (int off = 16; off > 0; off >>= 1)
            count += __shfl_down_sync(0xffffffffu, count, off);
        if (lane == 0) atomicAdd(output, count);
    }
}

// input, output are device pointers. Platform zeroes output.
extern "C" void solve(const int* input, int* output, int N, int M, int K, int S_DEP, int E_DEP,
                      int S_ROW, int E_ROW, int S_COL, int E_COL) {
    int plane_rows = E_ROW - S_ROW + 1;
    int warps = (E_DEP - S_DEP + 1) * plane_rows;
    int warps_per_block = 8;
    int blocks = (warps + warps_per_block - 1) / warps_per_block;
    if (blocks > 1024) blocks = 1024;
    subarray_sum_3d_kernel<<<blocks, warps_per_block * 32>>>(input, output, M, K, S_DEP, E_DEP,
                                                             S_ROW, E_ROW, S_COL, E_COL);
    cudaDeviceSynchronize();
}
