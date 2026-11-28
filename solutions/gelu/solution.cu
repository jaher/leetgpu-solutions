#include <cuda_runtime.h>
#include <math.h>

// Exact (non-approximate) GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
__global__ void gelu_kernel(const float* X, float* Y, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) Y[i] = 0.5f * X[i] * (1.0f + erff(X[i] * 0.70710678118654752440f));
}

// X, Y are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* X, float* Y, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    gelu_kernel<<<blocksPerGrid, threadsPerBlock>>>(X, Y, N);
    cudaDeviceSynchronize();
}
