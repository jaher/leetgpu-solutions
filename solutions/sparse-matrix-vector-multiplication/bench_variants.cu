// Round-3 variants for spmv (measurement harness, not shipped).
//   v0: shipped warp-per-row, lane-stride N
//   v1: float4 row loads (N%4==0), lane handles 4 consecutive
//   v2: 2-rows-per-warp (lane halves cover half the row each)
//   v3: block-per-row for short rows (multi-warp + smem reduce) — probe at
//       N=32-class shapes and the perf shape
//   v4: block-count sweep (warps/block 4 / 16)
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

__global__ void v0_kernel(const float* A, const float* x, float* y, int M, int N) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int lane = threadIdx.x & 31;
    if (row >= M) return;
    const float* a = A + (size_t)row * N;
    float acc = 0.0f;
    for (int i = lane; i < N; i += 32) acc += a[i] * x[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}
__global__ void v1_kernel(const float* A, const float* x, float* y, int M, int N) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int lane = threadIdx.x & 31;
    if (row >= M) return;
    const float4* a4 = (const float4*)(A + (size_t)row * N);
    const float4* x4 = (const float4*)x;
    int N4 = N / 4;
    float acc = 0.0f;
    for (int i = lane; i < N4; i += 32) {
        float4 av = a4[i], xv = x4[i];
        acc += av.x * xv.x + av.y * xv.y + av.z * xv.z + av.w * xv.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}
// v2: each warp handles 2 rows — lanes 0-15 row 2r, lanes 16-31 row 2r+1
__global__ void v2_kernel(const float* A, const float* x, float* y, int M, int N) {
    int warp = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int lane = threadIdx.x & 31;
    int half = lane & 15;
    int row = warp * 2 + (lane >> 4);
    if (row >= M) return;
    const float* a = A + (size_t)row * N;
    float acc = 0.0f;
    for (int i = half; i < N; i += 16) acc += a[i] * x[i];
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0x0000ffffu << (lane & 16), acc, off);
    if (half == 0) y[row] = acc;
}
int main() {
    int shapes[3][2] = {{1000, 10000}, {1000, 32}, {1000, 1024}};
    std::mt19937 rng(18);
    std::uniform_real_distribution<float> ud(-1, 1), sp(0, 1);
    for (int s = 0; s < 3; s++) {
        int M = shapes[s][0], N = shapes[s][1];
        std::vector<float> A((size_t)M * N), x(N), y(M);
        for (auto& v : A) if (sp(rng) < 0.35f) v = ud(rng);
        for (auto& v : x) v = ud(rng);
        float *da, *dx, *dy;
        cudaMalloc(&da, A.size() * 4); cudaMalloc(&dx, N * 4); cudaMalloc(&dy, M * 4);
        cudaMemcpy(da, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), N * 4, cudaMemcpyHostToDevice);
        printf("M=%d N=%d:\n", M, N);
        auto gate_run = [&](const char* name, auto&& fn) {
            cudaMemset(dy, 0, M * 4);
            fn();
            cudaError_t e = cudaDeviceSynchronize();
            if (e != cudaSuccess) { printf("  %-28s FAIL: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); return; }
            std::vector<float> got(M);
            cudaMemcpy(got.data(), dy, M * 4, cudaMemcpyDeviceToHost);
            double worst = 0; bool ok = true;
            for (int r = 0; r < M; r++) {
                double acc = 0;
                for (int c = 0; c < N; c++) acc += (double)A[(size_t)r * N + c] * x[c];
                double d = fabs(got[r] - acc) / (1e-4 + 1e-4 * fabs(acc));
                if (d > worst) worst = d;
                if (d > 1) ok = false;
            }
            if (!ok) { printf("  %-28s WRONG (worst %.2f)\n", name, worst); return; }
            float best = 1e9f;
            for (int run = 0; run < 3; run++)
                for (int r2 = 0; r2 < 5; r2++) {
                    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                    cudaEventRecord(t0);
                    fn();
                    cudaEventRecord(t1); cudaEventSynchronize(t1);
                    float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
                }
            double gb = 4.0 * ((size_t)M * N + N + M) / 1e9;
            printf("  %-28s %8.4f ms  (%7.1f GB/s)\n", name, best, gb / (best / 1e3));
        };
        int wpb = 8;
        gate_run("v0 warp-per-row (shipped)", [&] {
            v0_kernel<<<(M + wpb - 1) / wpb, wpb * 32>>>(da, dx, dy, M, N);
        });
        if (N % 4 == 0)
            gate_run("v1 float4 rows", [&] {
                v1_kernel<<<(M + wpb - 1) / wpb, wpb * 32>>>(da, dx, dy, M, N);
            });
        gate_run("v2 2-rows-per-warp", [&] {
            v2_kernel<<<((M + 1) / 2 + wpb - 1) / wpb, wpb * 32>>>(da, dx, dy, M, N);
        });
        gate_run("v4 warps/block=16", [&] {
            v0_kernel<<<(M + 15) / 16, 16 * 32>>>(da, dx, dy, M, N);
        });
        gate_run("v4b warps/block=4", [&] {
            v0_kernel<<<(M + 3) / 4, 4 * 32>>>(da, dx, dy, M, N);
        });
        cudaFree(da); cudaFree(dx); cudaFree(dy);
    }
    return 0;
}
