#include <cuda_runtime.h>

// Sum-reduce `input` (N floats) into `output` (single float).
// Tree reduction over shared memory; block partials are atomically added to
// the (zero-initialized) output.
__global__ void reduction_kernel(const float* input, float* output, int N) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * (blockDim.x * 2) + tid;

    float sum = 0.0f;
    if (i < N) sum = input[i];
    if (i + blockDim.x < N) sum += input[i + blockDim.x];
    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0) atomicAdd(output, sdata[0]);
}

// input, output are device pointers. The platform zero-initializes the
// size-1 out buffer, so atomicAdd from every block is safe.
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock * 2 - 1) / (threadsPerBlock * 2);
    if (blocksPerGrid < 1) blocksPerGrid = 1;

    reduction_kernel<<<blocksPerGrid, threadsPerBlock, threadsPerBlock * sizeof(float)>>>(
        input, output, N);
    cudaDeviceSynchronize();
}
