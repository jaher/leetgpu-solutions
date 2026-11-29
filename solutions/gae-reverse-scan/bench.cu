// Perf: GAE Reverse Scan — upstream perf shape B=64, S=4096 (262k
// outputs; tiny). Variants:
//   v1: thread-per-row serial reverse walk (64 threads)
//   v2: chunk-parallel 3-kernel (fold / carry-compose / apply) (shipped)
//   v3: v2 with CS=128 (more chunks)
//   v4: v2 with CS=1024 (fewer chunks)
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define CS 256

__global__ void gae_v1_kernel(const float* __restrict__ rewards, const float* __restrict__ values,
                              float* __restrict__ advantages, float gamma, float decay, int S) {
    int b = blockIdx.x;
    const float* r = rewards + (size_t)b * S;
    const float* v = values + (size_t)b * S;
    float* adv = advantages + (size_t)b * S;
    float carry = 0.0f;
    for (int i = S - 1; i >= 0; i--) {
        float nv = (i + 1 < S) ? v[i + 1] : 0.0f;
        float delta = r[i] + gamma * nv - v[i];
        carry = delta + decay * carry;
        adv[i] = carry;
    }
}

__global__ void fold_kernel(const float* __restrict__ rewards, const float* __restrict__ values,
                            float* __restrict__ chunkA, float* __restrict__ chunkB, float gamma,
                            float decay, int S, int cs) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int nchunks = (S + cs - 1) / cs;
    if (c >= nchunks) return;
    const float* r = rewards + (size_t)b * S;
    const float* v = values + (size_t)b * S;
    int c0 = c * cs, c1 = min(c0 + cs, S);
    float A = 1.0f, B = 0.0f;
    for (int i = c1 - 1; i >= c0; i--) {
        float nv = (i + 1 < S) ? v[i + 1] : 0.0f;
        float delta = r[i] + gamma * nv - v[i];
        B = delta + decay * B;
        A *= decay;
    }
    long long idx = (size_t)b * nchunks + c;
    chunkA[idx] = A;
    chunkB[idx] = B;
}

__global__ void carry_kernel(const float* __restrict__ chunkA, const float* __restrict__ chunkB,
                             float* __restrict__ carries, int S, int cs) {
    int b = blockIdx.x;
    int nchunks = (S + cs - 1) / cs;
    const float* A = chunkA + (size_t)b * nchunks;
    const float* B = chunkB + (size_t)b * nchunks;
    float* X = carries + (size_t)b * nchunks;
    float carry = 0.0f;
    for (int c = nchunks - 1; c >= 0; c--) {
        X[c] = carry;
        carry = B[c] + A[c] * carry;
    }
}

__global__ void apply_kernel(const float* __restrict__ rewards, const float* __restrict__ values,
                             const float* __restrict__ carries, float* __restrict__ advantages,
                             float gamma, float decay, int S, int cs) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int nchunks = (S + cs - 1) / cs;
    if (c >= nchunks) return;
    const float* r = rewards + (size_t)b * S;
    const float* v = values + (size_t)b * S;
    float* adv = advantages + (size_t)b * S;
    int c0 = c * cs, c1 = min(c0 + cs, S);
    float carry = carries[(size_t)b * nchunks + c];
    for (int i = c1 - 1; i >= c0; i--) {
        float nv = (i + 1 < S) ? v[i + 1] : 0.0f;
        float delta = r[i] + gamma * nv - v[i];
        carry = delta + decay * carry;
        adv[i] = carry;
    }
}

int main() {
    const int B = 64, S = 4096;
    float gamma = 0.99f, lam = 0.95f, decay = gamma * lam;
    size_t n = (size_t)B * S;
    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> R(n), V(n);
    for (auto& v : R) v = nd(rng);
    for (auto& v : V) v = nd(rng);
    float *dR, *dV, *dA, *dCA, *dCB, *dX;
    cudaMalloc(&dR, n * 4);
    cudaMalloc(&dV, n * 4);
    cudaMalloc(&dA, n * 4);
    cudaMalloc(&dCA, n * 4);  // upper bound nchunks <= S
    cudaMalloc(&dCB, n * 4);
    cudaMalloc(&dX, n * 4);
    cudaMemcpy(dR, R.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V.data(), n * 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b2;
    cudaEventCreate(&a);
    cudaEventCreate(&b2);
    const int iters = 50;
    auto time = [&](const char* name, auto&& launch) {
        for (int w = 0; w < 3; w++) launch(w);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) launch(it);
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        float ms;
        cudaEventElapsedTime(&ms, a, b2);
        printf("%-36s %.4f ms\n", name, ms / iters);
    };
    time("v1 thread-per-row serial", [&](int) {
        gae_v1_kernel<<<B, 1>>>(dR, dV, dA, gamma, decay, S);
    });
    auto chunked = [&](int cs) {
        int nc = (S + cs - 1) / cs;
        fold_kernel<<<B, nc>>>(dR, dV, dCA, dCB, gamma, decay, S, cs);
        carry_kernel<<<B, 1>>>(dCA, dCB, dX, S, cs);
        apply_kernel<<<B, nc>>>(dR, dV, dX, dA, gamma, decay, S, cs);
    };
    time("v2 chunked CS=256 (shipped)", [&](int) {
        chunked(256);
    });
    time("v3 chunked CS=128", [&](int) {
        chunked(128);
    });
    time("v4 chunked CS=1024", [&](int) {
        chunked(1024);
    });
    // cross-check
    {
        std::vector<float> o1(n), o2(n);
        gae_v1_kernel<<<B, 1>>>(dR, dV, dA, gamma, decay, S);
        cudaMemcpy(o1.data(), dA, n * 4, cudaMemcpyDeviceToHost);
        chunked(256);
        cudaMemcpy(o2.data(), dA, n * 4, cudaMemcpyDeviceToHost);
        float maxd = 0;
        for (size_t j = 0; j < n; j++) maxd = fmaxf(maxd, fabsf(o1[j] - o2[j]));
        printf("v1 vs v2 max diff: %g\n", maxd);
    }
    return 0;
}
