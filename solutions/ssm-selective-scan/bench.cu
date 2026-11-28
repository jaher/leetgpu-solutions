// Perf: SSM Selective Scan — upstream perf shape B=4, T=4096, D=512,
// N=16. 2048 independent (b,d) recurrences of 4096 sequential steps.
// Variants:
//   v1: warp-per-(b,d), h in registers, warp-shuffle C.h reduce
//   v3: v1 + __ldg on streamed arrays (shipped)
//   v2: block-per-(b,d) with 16 threads (one per n), block reduce via smem
//   v3: v1 + B/C staged through __ldg
//   v4: v1 + 16 warps per block (512 threads)
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

__global__ void ssm_v1(const float* __restrict__ u, const float* __restrict__ delta,
                       const float* __restrict__ A, const float* __restrict__ B,
                       const float* __restrict__ C, const float* __restrict__ skip, float* y,
                       int Bt, int T, int D, int N) {
    int bd = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (bd >= Bt * D) return;
    int b = bd / D;
    int d = bd % D;
    int lane = threadIdx.x % 32;
    float h = 0.0f;
    float a_reg = (lane < N) ? A[(size_t)d * N + lane] : 0.0f;
    float sk = skip[d];
    for (int t = 0; t < T; t++) {
        float dt = delta[((size_t)b * T + t) * D + d];
        float ut = u[((size_t)b * T + t) * D + d];
        if (lane < N) {
            float Bv = B[((size_t)b * T + t) * N + lane];
            h = expf(dt * a_reg) * h + dt * Bv * ut;
        }
        float contrib = (lane < N) ? C[((size_t)b * T + t) * N + lane] * h : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            contrib += __shfl_down_sync(0xffffffffu, contrib, off);
        if (lane == 0) y[((size_t)b * T + t) * D + d] = contrib + sk * ut;
    }
}

// v2: block per (b,d), 16 threads, smem reduce
__global__ void ssm_v2(const float* __restrict__ u, const float* __restrict__ delta,
                       const float* __restrict__ A, const float* __restrict__ B,
                       const float* __restrict__ C, const float* __restrict__ skip, float* y,
                       int Bt, int T, int D, int N) {
    int bd = blockIdx.x;
    if (bd >= Bt * D) return;
    int b = bd / D;
    int d = bd % D;
    int n = threadIdx.x;
    __shared__ float s_red[32];
    float h = 0.0f;
    float a_reg = (n < N) ? A[(size_t)d * N + n] : 0.0f;
    float sk = skip[d];
    for (int t = 0; t < T; t++) {
        float dt = delta[((size_t)b * T + t) * D + d];
        float ut = u[((size_t)b * T + t) * D + d];
        if (n < N) {
            float Bv = B[((size_t)b * T + t) * N + n];
            h = expf(dt * a_reg) * h + dt * Bv * ut;
        }
        float contrib = (n < N) ? C[((size_t)b * T + t) * N + n] * h : 0.0f;
        if (n < 32) s_red[n] = contrib;
        __syncthreads();
        if (n == 0) {
            float acc = 0.0f;
            for (int i = 0; i < N; i++) acc += s_red[i];
            y[((size_t)b * T + t) * D + d] = acc + sk * ut;
        }
        __syncthreads();
    }
}

// v3: v1 with __ldg on the streamed arrays
__global__ void ssm_v3(const float* __restrict__ u, const float* __restrict__ delta,
                       const float* __restrict__ A, const float* __restrict__ B,
                       const float* __restrict__ C, const float* __restrict__ skip, float* y,
                       int Bt, int T, int D, int N) {
    int bd = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (bd >= Bt * D) return;
    int b = bd / D;
    int d = bd % D;
    int lane = threadIdx.x % 32;
    float h = 0.0f;
    float a_reg = (lane < N) ? A[(size_t)d * N + lane] : 0.0f;
    float sk = skip[d];
    for (int t = 0; t < T; t++) {
        float dt = __ldg(&delta[((size_t)b * T + t) * D + d]);
        float ut = __ldg(&u[((size_t)b * T + t) * D + d]);
        if (lane < N) {
            float Bv = __ldg(&B[((size_t)b * T + t) * N + lane]);
            h = expf(dt * a_reg) * h + dt * Bv * ut;
        }
        float contrib = (lane < N) ? __ldg(&C[((size_t)b * T + t) * N + lane]) * h : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            contrib += __shfl_down_sync(0xffffffffu, contrib, off);
        if (lane == 0) y[((size_t)b * T + t) * D + d] = contrib + sk * ut;
    }
}

int main() {
    const int Bt = 4, T = 4096, D = 512, N = 16;
    size_t nu = (size_t)Bt * T * D, nbc = (size_t)Bt * T * N, na = (size_t)D * N;
    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> u01(0.f, 1.f);
    std::vector<float> u(nu), delta(nu), A(na), B(nbc), C(nbc), skip(D);
    for (auto& v : u) v = nd(rng);
    for (auto& v : delta) v = u01(rng) + 0.01f;
    for (auto& v : A) v = -u01(rng) - 0.01f;
    for (auto& v : B) v = nd(rng);
    for (auto& v : C) v = nd(rng);
    for (auto& v : skip) v = u01(rng);
    float *dU, *dD, *dA, *dB, *dC, *dS, *dY;
    cudaMalloc(&dU, nu * 4); cudaMalloc(&dD, nu * 4); cudaMalloc(&dA, na * 4);
    cudaMalloc(&dB, nbc * 4); cudaMalloc(&dC, nbc * 4); cudaMalloc(&dS, D * 4);
    cudaMalloc(&dY, nu * 4);
    cudaMemcpy(dU, u.data(), nu * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dD, delta.data(), nu * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dA, A.data(), na * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), nbc * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dC, C.data(), nbc * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dS, skip.data(), D * 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b2;
    cudaEventCreate(&a);
    cudaEventCreate(&b2);
    const int iters = 10;
    auto time = [&](const char* name, auto&& launch) {
        for (int w = 0; w < 2; w++) launch(w);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) launch(it);
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        float ms;
        cudaEventElapsedTime(&ms, a, b2);
        printf("%-44s %.4f ms\n", name, ms / iters);
    };
    int wpb8 = 8, wpb16 = 16;
    time("v1 warp-per-bd (8 warps/block)", [&](int) {
        int blocks = (Bt * D + wpb8 - 1) / wpb8;
        ssm_v1<<<blocks, wpb8 * 32>>>(dU, dD, dA, dB, dC, dS, dY, Bt, T, D, N);
    });
    time("v4 warp-per-bd (16 warps/block)", [&](int) {
        int blocks = (Bt * D + wpb16 - 1) / wpb16;
        ssm_v1<<<blocks, wpb16 * 32>>>(dU, dD, dA, dB, dC, dS, dY, Bt, T, D, N);
    });
    time("v2 block-per-bd (16 threads)", [&](int) {
        ssm_v2<<<Bt * D, 32>>>(dU, dD, dA, dB, dC, dS, dY, Bt, T, D, N);
    });
    time("v3 warp-per-bd + __ldg (shipped)", [&](int) {
        int blocks = (Bt * D + wpb8 - 1) / wpb8;
        ssm_v3<<<blocks, wpb8 * 32>>>(dU, dD, dA, dB, dC, dS, dY, Bt, T, D, N);
    });
    return 0;
}
