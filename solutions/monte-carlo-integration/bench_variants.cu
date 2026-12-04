// Round-4 variants for monte-carlo (measurement harness, not shipped).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>
__global__ void v0_kernel(const float4* Y, float* out, int N4) {
    float acc = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N4; i += stride) {
        float4 y = Y[i];
        acc += y.x + y.y + y.z + y.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, acc);
}
__global__ void scale_kernel(float* out, float s) { out[0] *= s; }
__global__ void fused_scale_kernel(float* out, float s) { out[0] *= s; }  // same; measured as 3-launch vs shipped
int main() {
    int N = 10000000, N4 = N / 4;
    std::mt19937 rng(35);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    std::vector<float> Y(N);
    for (auto& v : Y) v = ud(rng);
    float *d_y, *d_r;
    cudaMalloc(&d_y, N * 4); cudaMalloc(&d_r, 4);
    cudaMemcpy(d_y, Y.data(), N * 4, cudaMemcpyHostToDevice);
    double gb = 4.0 * N / 1e9;
    auto run = [&](const char* name, auto&& fn) {
        cudaMemset(d_r, 0, 4);
        fn();
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  %-30s FAIL: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); return; }
        float best = 1e9f;
        for (int run2 = 0; run2 < 3; run2++)
            for (int r = 0; r < 5; r++) {
                cudaMemset(d_r, 0, 4);
                cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                cudaEventRecord(t0);
                fn();
                cudaEventRecord(t1); cudaEventSynchronize(t1);
                float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
            }
        printf("  %-30s %8.4f ms  (%7.1f GB/s)\n", name, best, gb / (best / 1e3));
    };
    run("v0 shipped (cap 1024 + finalize)", [&] {
        v0_kernel<<<1024, 256>>>((const float4*)d_y, d_r, N4);
        scale_kernel<<<1, 1>>>(d_r, 1.0f / N);
    });
    run("v1 no finalize (scale host-side)", [&] {
        v0_kernel<<<1024, 256>>>((const float4*)d_y, d_r, N4);
    });
    run("v2 cap 512", [&] {
        v0_kernel<<<512, 256>>>((const float4*)d_y, d_r, N4);
    });
    run("v3 cap 4096", [&] {
        v0_kernel<<<4096, 256>>>((const float4*)d_y, d_r, N4);
    });
    cudaFree(d_y); cudaFree(d_r);
    return 0;
}
