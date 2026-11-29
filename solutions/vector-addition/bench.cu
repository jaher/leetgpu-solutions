// Perf: Vector Addition — N=25M (upstream perf shape, 200MB total traffic).
// Variants:
//   v1: scalar one-thread-per-element (original)
//   v2: float4 vectorized (shipped)
#include <cuda_runtime.h>
#include <cstdio>
#include <random>
#include <vector>

__global__ void va_scalar(const float* __restrict__ A, const float* __restrict__ B,
                          float* __restrict__ C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}

__global__ void va_f4(const float4* __restrict__ A, const float4* __restrict__ B,
                      float4* __restrict__ C, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 a = A[i], b = B[i];
        C[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

int main() {
    const int N = 25000000;
    size_t n = N;
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> A(n), B(n);
    for (auto& v : A) v = u(rng);
    for (auto& v : B) v = u(rng);
    float *dA, *dB, *dC;
    cudaMalloc(&dA, n * 4); cudaMalloc(&dB, n * 4); cudaMalloc(&dC, n * 4);
    cudaMemcpy(dA, A.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), n * 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b2;
    cudaEventCreate(&a);
    cudaEventCreate(&b2);
    const int iters = 30;
    auto time = [&](const char* name, auto&& launch) {
        for (int w = 0; w < 3; w++) launch(w);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) launch(it);
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        float ms;
        cudaEventElapsedTime(&ms, a, b2);
        float gb = n * 4.0f * 3 / 1e9f;
        printf("%-28s %.4f ms  (%.0f GB/s)\n", name, ms / iters, gb / (ms / iters / 1000.f));
    };
    time("v1 scalar", [&](int) {
        va_scalar<<<(N + 255) / 256, 256>>>(dA, dB, dC, N);
    });
    time("v2 float4 (shipped)", [&](int) {
        va_f4<<<(N / 4 + 255) / 256, 256>>>((const float4*)dA, (const float4*)dB, (float4*)dC, N / 4);
    });
    return 0;
}
