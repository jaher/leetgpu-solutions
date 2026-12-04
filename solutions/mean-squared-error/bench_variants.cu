// Round-4 variants for MSE (measurement harness, not shipped).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>
__global__ void v0_kernel(const float4* P, const float4* T, float* out, int N4) {
    float acc = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N4; i += stride) {
        float4 p = P[i];
        float4 t = T[i];
        float4 d = {p.x - t.x, p.y - t.y, p.z - t.z, p.w - t.w};
        acc += d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, acc);
}
__global__ void v1_partial(const float4* P, const float4* T, float* partials, int N4) {
    float acc = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N4; i += stride) {
        float4 p = P[i];
        float4 t = T[i];
        float4 d = {p.x - t.x, p.y - t.y, p.z - t.z, p.w - t.w};
        acc += d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) partials[blockIdx.x] = acc;
}
__global__ void v1_final(const float* partials, float* out, int nb, float inv_n) {
    float acc = 0.0f;
    for (int i = threadIdx.x; i < nb; i += blockDim.x) acc += partials[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    __shared__ float sw[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sw[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) out[0] = v * inv_n;
    }
}
int main() {
    int N = 50000000, N4 = N / 4;
    std::mt19937 rng(40);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> P(N), T(N);
    for (auto& v : P) v = nd(rng);
    for (auto& v : T) v = nd(rng);
    float *d_p, *d_t, *d_m, *d_part;
    cudaMalloc(&d_p, N * 4); cudaMalloc(&d_t, N * 4);
    cudaMalloc(&d_m, 4); cudaMalloc(&d_part, 4096 * 4);
    cudaMemcpy(d_p, P.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_t, T.data(), N * 4, cudaMemcpyHostToDevice);
    double gb = 8.0 * N / 1e9;
    double ref = 0;
    for (int i = 0; i < N; i += 9973) { double d = P[i] - T[i]; ref += d * d; }
    auto run = [&](const char* name, auto&& fn) {
        cudaMemset(d_m, 0, 4);
        fn();
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  %-30s FAIL: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); return; }
        float best = 1e9f;
        for (int run2 = 0; run2 < 3; run2++)
            for (int r = 0; r < 5; r++) {
                cudaMemset(d_m, 0, 4);
                cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                cudaEventRecord(t0);
                fn();
                cudaEventRecord(t1); cudaEventSynchronize(t1);
                float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
            }
        printf("  %-30s %8.4f ms  (%7.1f GB/s)\n", name, best, gb / (best / 1e3));
    };
    run("v0 shipped (atomic tail, cap 1024)", [&] {
        v0_kernel<<<1024, 256>>>((const float4*)d_p, (const float4*)d_t, d_m, N4);
    });
    run("v1 two-level partials+finalize", [&] {
        v1_partial<<<2048, 256>>>((const float4*)d_p, (const float4*)d_t, d_part, N4);
        v1_final<<<1, 256>>>(d_part, d_m, 2048, 1.0f / N);
    });
    run("v2a cap 512", [&] {
        v0_kernel<<<512, 256>>>((const float4*)d_p, (const float4*)d_t, d_m, N4);
    });
    run("v2b cap 4096", [&] {
        v0_kernel<<<4096, 256>>>((const float4*)d_p, (const float4*)d_t, d_m, N4);
    });
    cudaFree(d_p); cudaFree(d_t); cudaFree(d_m); cudaFree(d_part);
    return 0;
}
