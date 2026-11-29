#include <cuda_runtime.h>
#include <stdio.h>
#include <vector>

__global__ void zero_k(float* __restrict__ out, long long total) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) out[i] = 0.0f;
}
// v1: thread per (n,d)
__global__ void scatter_v1(const float* __restrict__ src, const int* __restrict__ index,
                           float* __restrict__ out, int N, int D) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    long long total = (long long)N * D;
    for (; i < total; i += stride) {
        int n = (int)(i / D), d = (int)(i % D);
        atomicAdd(&out[(size_t)index[n] * D + d], src[i]);
    }
}
// v2: thread per source ROW, sequential D loop (fewer index reads, better src locality)
__global__ void scatter_v2(const float* __restrict__ src, const int* __restrict__ index,
                           float* __restrict__ out, int N, int D) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; n < N; n += stride) {
        const float* s = src + (size_t)n * D;
        float* o = out + (size_t)index[n] * D;
        for (int d = 0; d < D; d++) atomicAdd(&o[d], s[d]);
    }
}
int main() {
    int N = 1000000, D = 128, M = 50000;
    size_t ns = (size_t)N * D, no = (size_t)M * D;
    std::vector<float> hs(ns, 0.001f);
    std::vector<int> hi(N);
    for (int i = 0; i < N; i++) hi[i] = (int)((i * 2654435761u) % (unsigned)M);
    float *ds, *doo; int* di;
    cudaMalloc(&ds, ns*4); cudaMalloc(&doo, no*4); cudaMalloc(&di, N*4);
    cudaMemcpy(ds, hs.data(), ns*4, cudaMemcpyHostToDevice);
    cudaMemcpy(di, hi.data(), N*4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    const int ITERS = 10;
    zero_k<<<2048, 256>>>(doo, no);
    scatter_v1<<<8192, 256>>>(ds, di, doo, N, D); cudaDeviceSynchronize();
    cudaEventRecord(a);
    for (int t = 0; t < ITERS; t++) { zero_k<<<2048,256>>>(doo, no); scatter_v1<<<8192,256>>>(ds, di, doo, N, D); }
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms1; cudaEventElapsedTime(&ms1, a, b); ms1 /= ITERS;
    zero_k<<<2048, 256>>>(doo, no);
    scatter_v2<<<8192, 256>>>(ds, di, doo, N, D); cudaDeviceSynchronize();
    cudaEventRecord(a);
    for (int t = 0; t < ITERS; t++) { zero_k<<<2048,256>>>(doo, no); scatter_v2<<<8192,256>>>(ds, di, doo, N, D); }
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms2; cudaEventElapsedTime(&ms2, a, b); ms2 /= ITERS;
    printf("scatter-add N=1M D=128 M=50k: (n,d)-threads %.3f ms | row-threads %.3f ms | %.2fx\n",
           ms1, ms2, ms1 / ms2);
    return 0;
}
