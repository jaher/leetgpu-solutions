#include <cuda_runtime.h>

// Count occurrences of value P in an N x M x K int32 array (LeetGPU #45).
// Flat count — shape-independent (same kernel as #43/#44).
// Design: grid-stride compare + register count, warp-shuffle reduce (T37),
// warp-leader atomicAdd into the zeroed output.
__global__ void count_kernel(const int* input, int* output, int total, int K) {
    int count = 0;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < total; i += stride) count += (input[i] == K) ? 1 : 0;
    for (int off = 16; off > 0; off >>= 1) count += __shfl_down_sync(0xffffffffu, count, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(output, count);
}

// input, output are device pointers. Platform zeroes output.
extern "C" void solve(const int* input, int* output, int N, int M, int K, int P) {
    int total = N * M * K;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    count_kernel<<<blocks, threads>>>(input, output, total, P);
    cudaDeviceSynchronize();
}
