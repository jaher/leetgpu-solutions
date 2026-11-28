#include <cuda_runtime.h>

// Subarray sum (LeetGPU #47): output[0] = sum input[S..E] inclusive, int32.
// Grid-stride over the range, warp-shuffle reduce, warp-leader atomicAdd.
__global__ void subarray_sum_kernel(const int* input, int* output, int S, int E) {
    int count = 0;
    int idx = S + blockIdx.x * blockDim.x + threadIdx.x;
    int n = E - S + 1;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i <= E; i += stride) count += input[i];
    (void)n;
    for (int off = 16; off > 0; off >>= 1) count += __shfl_down_sync(0xffffffffu, count, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(output, count);
}

// input, output are device pointers. Platform zeroes output.
extern "C" void solve(const int* input, int* output, int N, int S, int E) {
    (void)N;
    int n = E - S + 1;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    subarray_sum_kernel<<<blocks, threads>>>(input, output, S, E);
    cudaDeviceSynchronize();
}
