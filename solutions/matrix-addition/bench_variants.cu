// Variant bench for matrix-addition (measurement harness, not shipped).
//   v0: shipped float4 bulk + tail
//   v1: float4 with __stcs streaming stores (bypass L2 write-allocate)
//   v2: threads=512 sweep
//   v3: grid-stride persistent (2 blocks/SM fixed)
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

__global__ void v0_kernel(const float4* __restrict__ A, const float4* __restrict__ B,
                          float4* __restrict__ C, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 a = A[i], b = B[i];
        C[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}
__global__ void v1_kernel(const float4* __restrict__ A, const float4* __restrict__ B,
                          float4* __restrict__ C, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 a = A[i], b = B[i];
        float4 c = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        __stcs(&C[i], c);
    }
}
// v3: persistent grid-stride
__global__ void v3_kernel(const float4* __restrict__ A, const float4* __restrict__ B,
                          float4* __restrict__ C, int n4) {
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 a = A[i], b = B[i];
        C[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}
int main() {
    int N = 4096;
    int total = N * N, n4 = total / 4;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> A(total), B(total), C(total);
    for (auto& v : A) v = ud(rng);
    for (auto& v : B) v = ud(rng);
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, total * 4); cudaMalloc(&d_b, total * 4); cudaMalloc(&d_c, total * 4);
    cudaMemcpy(d_a, A.data(), total * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, B.data(), total * 4, cudaMemcpyHostToDevice);
    double gb = 3.0 * total * 4 / 1e9;
    struct Var { const char* name; void (*fn)(const float4*, const float4*, float4*, int, int, int); };
    auto run = [&](const char* name, void (*fn)(const float4*, const float4*, float4*, int, int, int),
                   int blocks, int threads) {
        fn((const float4*)d_a, (const float4*)d_b, (float4*)d_c, n4, blocks, threads);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  %-28s FAIL: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); return; }
        // correctness
        cudaMemcpy(C.data(), d_c, total * 4, cudaMemcpyDeviceToHost);
        double worst = 0;
        for (int k = 0; k < total; k += 997) {
            double d = fabs(C[k] - (A[k] + B[k]));
            if (d > worst) worst = d;
        }
        float best = 1e9f;
        for (int run = 0; run < 3; run++)
            for (int r = 0; r < 5; r++) {
                cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                cudaEventRecord(t0);
                fn((const float4*)d_a, (const float4*)d_b, (float4*)d_c, n4, blocks, threads);
                cudaEventRecord(t1); cudaEventSynchronize(t1);
                float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
            }
        printf("  %-28s %8.4f ms  (%7.1f GB/s) worst-diff %.2e\n", name, best, gb / (best / 1e3), worst);
    };
    auto f0 = [](const float4* a, const float4* b, float4* c, int n, int blocks, int threads) {
        v0_kernel<<<(n + threads - 1) / threads, threads>>>(a, b, c, n);
        cudaDeviceSynchronize();
    };
    auto f1 = [](const float4* a, const float4* b, float4* c, int n, int blocks, int threads) {
        v1_kernel<<<(n + threads - 1) / threads, threads>>>(a, b, c, n);
        cudaDeviceSynchronize();
    };
    auto f2 = [](const float4* a, const float4* b, float4* c, int n, int blocks, int threads) {
        v0_kernel<<<(n + threads - 1) / threads, threads>>>(a, b, c, n);
        cudaDeviceSynchronize();
    };
    auto f3 = [](const float4* a, const float4* b, float4* c, int n, int blocks, int threads) {
        v3_kernel<<<blocks, threads>>>(a, b, c, n);
        cudaDeviceSynchronize();
    };
    run("v0 shipped (256thr, plain st)", f0, 0, 256);
    run("v1 __stcs streaming stores", f1, 0, 256);
    run("v2 threads=512", f2, 0, 512);
    run("v3 persistent 98 blocks x256", f3, 98, 256);
    run("v3b persistent 196 blocks x256", f3, 196, 256);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    return 0;
}
