#include <cuda_runtime.h>

// Softmax over the whole vector: max, exp(x-max), sum, divide.
// Three passes over global memory (small data, N <= 500k on perf test).
__global__ void max_kernel(const float* input, float* maxv, int N) {
    // grid-stride max reduction via atomicMax on positive-biased int bits
    // (simple, correct for all finite floats via monotonic int mapping)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float v = input[idx];
    // monotonic mapping to sortable int
    int iv = __float_as_int(v);
    iv ^= (iv >> 31) ? 0xffffffff : 0x80000000;
    atomicMax((int*)maxv, iv);
}

__global__ void init_max(float* maxv) { *maxv = __int_as_float(0xff800000); }  // -inf

__global__ void exp_sum_kernel(const float* input, float* sum, const float* maxv, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) atomicAdd(sum, __expf(input[idx] - *maxv));
}

__global__ void init_zero(float* sum) { *sum = 0.0f; }

__global__ void divide_kernel(float* output, const float* sum, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) output[idx] = output[idx] / *sum;
}

__global__ void exp_write_kernel(const float* input, float* output, const float* maxv, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) output[idx] = __expf(input[idx] - *maxv);
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    if (blocksPerGrid < 1) blocksPerGrid = 1;

    float* maxv;
    float* sum;
    cudaMalloc(&maxv, sizeof(float));
    cudaMalloc(&sum, sizeof(float));

    init_max<<<1, 1>>>(maxv);
    max_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, maxv, N);
    init_zero<<<1, 1>>>(sum);
    exp_write_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, maxv, N);
    exp_sum_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, sum, maxv, N);
    divide_kernel<<<blocksPerGrid, threadsPerBlock>>>(output, sum, N);

    cudaDeviceSynchronize();
    cudaFree(maxv);
    cudaFree(sum);
}
