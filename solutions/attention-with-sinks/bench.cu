// Perf: Attention With Sinks — upstream perf shape M=5000, d=128,
// ns=4, ws=1024. Each query touches min(ns, i+1) + window keys
// (~1028 for i > ws). Variants:
//   v1: warp-per-row online softmax over the two segments (shipped)
//   v2: v1 with 4 rows/block (occupancy probe)
//   v3: v1 with __ldg on K/V
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

__device__ __forceinline__ void fold_key(const float* __restrict__ krow,
                                         const float* __restrict__ vrow, const float* qv,
                                         float* acc, float* m, float* sum, int d, int lane,
                                         int dl, float inv_scale) {
    float part = 0.0f;
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        if (idx < d) part += qv[t] * krow[idx];
    }
    for (int off = 16; off > 0; off >>= 1)
        part += __shfl_down_sync(0xffffffffu, part, off);
    float score = __shfl_sync(0xffffffffu, part, 0) * inv_scale;
    float m2 = fmaxf(*m, score);
    float w_new = expf(score - m2);
    float scale_old = (*m == -INFINITY) ? 0.0f : expf(*m - m2);
    *sum = *sum * scale_old + w_new;
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        if (idx < d) acc[t] = acc[t] * scale_old + w_new * vrow[idx];
    }
    *m = m2;
}

__global__ void sa_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                          const float* __restrict__ V, float* __restrict__ output, int M, int d,
                          int ns, int ws) {
    int block_rows = blockDim.x / 32;
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int i = blockIdx.x * block_rows + warp;
    if (i >= M) return;
    const float* qrow = Q + (size_t)i * d;
    int dl = (d + 31) / 32;
    if (dl > 16) dl = 16;
    float qv[16];
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        qv[t] = (idx < d) ? qrow[idx] : 0.0f;
    }
    float m = -INFINITY, sum = 0.0f;
    float acc[16];
    for (int t = 0; t < dl; t++) acc[t] = 0.0f;
    float inv_scale = rsqrtf((float)d);
    int s1end = ns < i + 1 ? ns : i + 1;
    for (int j = 0; j < s1end; j++)
        fold_key(K + (size_t)j * d, V + (size_t)j * d, qv, acc, &m, &sum, d, lane, dl,
                 inv_scale);
    int wstart = i - ws + 1;
    if (wstart < s1end) wstart = s1end;
    for (int j = wstart; j <= i; j++)
        fold_key(K + (size_t)j * d, V + (size_t)j * d, qv, acc, &m, &sum, d, lane, dl,
                 inv_scale);
    float inv = 1.0f / sum;
    float* orow = output + (size_t)i * d;
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        if (idx < d) orow[idx] = acc[t] * inv;
    }
}

__global__ void sa_ldg_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                              const float* __restrict__ V, float* __restrict__ output, int M,
                              int d, int ns, int ws) {
    int block_rows = blockDim.x / 32;
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int i = blockIdx.x * block_rows + warp;
    if (i >= M) return;
    const float* qrow = Q + (size_t)i * d;
    int dl = (d + 31) / 32;
    if (dl > 16) dl = 16;
    float qv[16];
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        qv[t] = (idx < d) ? qrow[idx] : 0.0f;
    }
    float m = -INFINITY, sum = 0.0f;
    float acc[16];
    for (int t = 0; t < dl; t++) acc[t] = 0.0f;
    float inv_scale = rsqrtf((float)d);
    int s1end = ns < i + 1 ? ns : i + 1;
    for (int j = 0; j < s1end; j++) {
        const float* kr = K + (size_t)j * d;
        const float* vr = V + (size_t)j * d;
        float part = 0.0f;
        for (int t = 0; t < dl; t++) {
            int idx = lane * dl + t;
            if (idx < d) part += qv[t] * __ldg(&kr[idx]);
        }
        for (int off = 16; off > 0; off >>= 1)
            part += __shfl_down_sync(0xffffffffu, part, off);
        float score = __shfl_sync(0xffffffffu, part, 0) * inv_scale;
        float m2 = fmaxf(m, score);
        float w_new = expf(score - m2);
        float scale_old = (m == -INFINITY) ? 0.0f : expf(m - m2);
        sum = sum * scale_old + w_new;
        for (int t = 0; t < dl; t++) {
            int idx = lane * dl + t;
            if (idx < d) acc[t] = acc[t] * scale_old + w_new * __ldg(&vr[idx]);
        }
        m = m2;
    }
    int wstart = i - ws + 1;
    if (wstart < s1end) wstart = s1end;
    for (int j = wstart; j <= i; j++) {
        const float* kr = K + (size_t)j * d;
        const float* vr = V + (size_t)j * d;
        float part = 0.0f;
        for (int t = 0; t < dl; t++) {
            int idx = lane * dl + t;
            if (idx < d) part += qv[t] * __ldg(&kr[idx]);
        }
        for (int off = 16; off > 0; off >>= 1)
            part += __shfl_down_sync(0xffffffffu, part, off);
        float score = __shfl_sync(0xffffffffu, part, 0) * inv_scale;
        float m2 = fmaxf(m, score);
        float w_new = expf(score - m2);
        float scale_old = (m == -INFINITY) ? 0.0f : expf(m - m2);
        sum = sum * scale_old + w_new;
        for (int t = 0; t < dl; t++) {
            int idx = lane * dl + t;
            if (idx < d) acc[t] = acc[t] * scale_old + w_new * __ldg(&vr[idx]);
        }
        m = m2;
    }
    float inv = 1.0f / sum;
    float* orow = output + (size_t)i * d;
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        if (idx < d) orow[idx] = acc[t] * inv;
    }
}

int main() {
    const int M = 5000, d = 128, ns = 4, ws = 1024;
    size_t n = (size_t)M * d;
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> Q(n), K(n), V(n);
    for (auto& v : Q) v = u(rng);
    for (auto& v : K) v = u(rng);
    for (auto& v : V) v = u(rng);
    float *dQ, *dK, *dV, *dO;
    cudaMalloc(&dQ, n * 4); cudaMalloc(&dK, n * 4); cudaMalloc(&dV, n * 4); cudaMalloc(&dO, n * 4);
    cudaMemcpy(dQ, Q.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dK, K.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V.data(), n * 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b2;
    cudaEventCreate(&a);
    cudaEventCreate(&b2);
    const int iters = 20;
    auto time = [&](const char* name, auto&& launch) {
        for (int w = 0; w < 3; w++) launch(w);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) launch(it);
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        float ms;
        cudaEventElapsedTime(&ms, a, b2);
        printf("%-40s %.4f ms\n", name, ms / iters);
    };
    time("v1 warp-per-row 8 rows/block (shipped)", [&](int) {
        sa_kernel<<<(M + 7) / 8, 256>>>(dQ, dK, dV, dO, M, d, ns, ws);
    });
    time("v2 warp-per-row 4 rows/block", [&](int) {
        sa_kernel<<<(M + 3) / 4, 128>>>(dQ, dK, dV, dO, M, d, ns, ws);
    });
    time("v3 warp-per-row + __ldg", [&](int) {
        sa_ldg_kernel<<<(M + 7) / 8, 256>>>(dQ, dK, dV, dO, M, d, ns, ws);
    });
    // cross-check
    {
        std::vector<float> o1(n), o2(n);
        sa_kernel<<<(M + 7) / 8, 256>>>(dQ, dK, dV, dO, M, d, ns, ws);
        cudaMemcpy(o1.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        sa_ldg_kernel<<<(M + 7) / 8, 256>>>(dQ, dK, dV, dO, M, d, ns, ws);
        cudaMemcpy(o2.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        float maxd = 0;
        for (size_t j = 0; j < n; j++) maxd = fmaxf(maxd, fabsf(o1[j] - o2[j]));
        printf("v1 vs v3 max diff: %g\n", maxd);
    }
    return 0;
}
