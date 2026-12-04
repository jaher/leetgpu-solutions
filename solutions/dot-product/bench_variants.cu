// Round-3 variants for dot-product (measurement harness, not shipped).
//   v0: shipped (float4 grid-stride, warp shuffle, atomicAdd tail, cap 1024)
//   v1: two-level — block partials to buffer + finalize kernel (no atomics
//       on the hot path beyond none)
//   v2: block-cap sweep 512 / 2048 / 4096
//   v3: persistent grid (2 blocks/SM)
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

__global__ void v0_kernel(const float4* A, const float4* B, float* result, int N4) {
    float acc = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N4; i += stride) {
        float4 a = A[i];
        float4 b = B[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(result, acc);
}
// v1: partials — same body, writes partials[blockIdx.x]
__global__ void v1_kernel(const float4* A, const float4* B, float* partials, int N4) {
    float acc = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N4; i += stride) {
        float4 a = A[i];
        float4 b = B[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) partials[blockIdx.x] = acc;
}
__global__ void v1_final(const float* partials, float* result, int nb) {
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
        if (lane == 0) *result = v;
    }
}
int main() {
    int N = 4194304, N4 = N / 4;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> A(N), B(N);
    for (auto& v : A) v = nd(rng);
    for (auto& v : B) v = nd(rng);
    float *d_a, *d_b, *d_r, *d_p;
    cudaMalloc(&d_a, N * 4); cudaMalloc(&d_b, N * 4);
    cudaMalloc(&d_r, 4); cudaMalloc(&d_p, 4096 * 4);
    cudaMemcpy(d_a, A.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, B.data(), N * 4, cudaMemcpyHostToDevice);
    double ref = 0;
    for (int i = 0; i < N; i++) ref += (double)A[i] * B[i];
    double gb = 2.0 * N * 4 / 1e9;
    auto run = [&](const char* name, auto&& fn) {
        cudaMemset(d_r, 0, 4);
        fn(0, 0);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  %-32s FAIL: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); return; }
        float got;
        cudaMemcpy(&got, d_r, 4, cudaMemcpyDeviceToHost);
        double err = fabs(got - ref) / (1e-3 + 1e-3 * fabs(ref));
        float best = 1e9f;
        for (int run2 = 0; run2 < 3; run2++)
            for (int r = 0; r < 5; r++) {
                cudaMemset(d_r, 0, 4);
                cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                cudaEventRecord(t0);
                fn(0, 0);
                cudaEventRecord(t1); cudaEventSynchronize(t1);
                float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
            }
        printf("  %-32s %8.4f ms  (%7.1f GB/s) err/tol %.4f\n", name, best, gb / (best / 1e3), err);
    };
    auto f0 = [&](int, int) {
        v0_kernel<<<1024, 256>>>((const float4*)d_a, (const float4*)d_b, d_r, N4);
    };
    auto f512 = [&](int, int) {
        v0_kernel<<<512, 256>>>((const float4*)d_a, (const float4*)d_b, d_r, N4);
    };
    auto f2048 = [&](int, int) {
        v0_kernel<<<2048, 256>>>((const float4*)d_a, (const float4*)d_b, d_r, N4);
    };
    auto f4096 = [&](int, int) {
        v0_kernel<<<4096, 256>>>((const float4*)d_a, (const float4*)d_b, d_r, N4);
    };
    auto fpers = [&](int, int) {
        int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
        v0_kernel<<<sms * 2, 256>>>((const float4*)d_a, (const float4*)d_b, d_r, N4);
    };
    auto f1v = [&](int, int) {
        v1_kernel<<<1024, 256>>>((const float4*)d_a, (const float4*)d_b, d_p, N4);
        v1_final<<<1, 256>>>(d_p, d_r, 1024);
    };
    run("v0 shipped (atomic tail, cap 1024)", f0);
    run("v1 two-level partials+finalize", f1v);
    run("v2a cap 512", f512);
    run("v2b cap 2048", f2048);
    run("v2c cap 4096", f4096);
    run("v3 persistent 2 blocks/SM", fpers);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_r); cudaFree(d_p);
    return 0;
}
