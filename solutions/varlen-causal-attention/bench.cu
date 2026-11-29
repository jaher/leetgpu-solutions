// Perf: Varlen Causal Attention — upstream perf shape T=8192, S=32,
// d=64, lengths [128,256,384,192,320,256,224,288] x4.
// Variants:
//   v1: warp-per-query-row online softmax (shipped)
//   v2: 16 rows per block (occupancy probe)
//   v3: v1 + __ldg on K/V rows
//   v4: block-per-sequence-tile (32 rows x 32 keys, smem K/V tiles) —
//       bigger rewrite, only if v1 is far from bandwidth
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

__global__ void va_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                          const float* __restrict__ V, const int* __restrict__ cu,
                          float* __restrict__ output, int T, int d, int S) {
    extern __shared__ int s_cu[];
    for (int j = threadIdx.x; j <= S; j += blockDim.x) s_cu[j] = cu[j];
    __syncthreads();
    int block_rows = blockDim.x / 32;
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * block_rows + warp;
    if (row >= T) return;
    int lo = 0, hi = S;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (s_cu[mid] <= row) lo = mid;
        else hi = mid - 1;
    }
    int s = lo;
    int seq_start = s_cu[s];
    int pos = row - seq_start;
    int nkeys = pos + 1;
    int dl = (d + 31) / 32;
    if (dl > 16) dl = 16;
    float qv[16];
    const float* qrow = Q + (size_t)row * d;
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        qv[t] = (idx < d) ? qrow[idx] : 0.0f;
    }
    float m = -INFINITY, sum = 0.0f;
    float acc[16];
    for (int t = 0; t < dl; t++) acc[t] = 0.0f;
    float inv_scale = rsqrtf((float)d);
    const float* Kseq = K + (size_t)seq_start * d;
    const float* Vseq = V + (size_t)seq_start * d;
    for (int j = 0; j < nkeys; j++) {
        const float* krow = Kseq + (size_t)j * d;
        const float* vrow = Vseq + (size_t)j * d;
        float part = 0.0f;
        for (int t = 0; t < dl; t++) {
            int idx = lane * dl + t;
            if (idx < d) part += qv[t] * krow[idx];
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
            if (idx < d) acc[t] = acc[t] * scale_old + w_new * vrow[idx];
        }
        m = m2;
    }
    float inv = 1.0f / sum;
    float* orow = output + (size_t)row * d;
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        if (idx < d) orow[idx] = acc[t] * inv;
    }
}

// v3: __ldg on K/V
__global__ void va_ldg_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                              const float* __restrict__ V, const int* __restrict__ cu,
                              float* __restrict__ output, int T, int d, int S) {
    extern __shared__ int s_cu[];
    for (int j = threadIdx.x; j <= S; j += blockDim.x) s_cu[j] = cu[j];
    __syncthreads();
    int block_rows = blockDim.x / 32;
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * block_rows + warp;
    if (row >= T) return;
    int lo = 0, hi = S;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (s_cu[mid] <= row) lo = mid;
        else hi = mid - 1;
    }
    int s = lo;
    int seq_start = s_cu[s];
    int pos = row - seq_start;
    int nkeys = pos + 1;
    int dl = (d + 31) / 32;
    if (dl > 16) dl = 16;
    float qv[16];
    const float* qrow = Q + (size_t)row * d;
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        qv[t] = (idx < d) ? qrow[idx] : 0.0f;
    }
    float m = -INFINITY, sum = 0.0f;
    float acc[16];
    for (int t = 0; t < dl; t++) acc[t] = 0.0f;
    float inv_scale = rsqrtf((float)d);
    const float* Kseq = K + (size_t)seq_start * d;
    const float* Vseq = V + (size_t)seq_start * d;
    for (int j = 0; j < nkeys; j++) {
        const float* krow = Kseq + (size_t)j * d;
        const float* vrow = Vseq + (size_t)j * d;
        float part = 0.0f;
        for (int t = 0; t < dl; t++) {
            int idx = lane * dl + t;
            if (idx < d) part += qv[t] * __ldg(&krow[idx]);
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
            if (idx < d) acc[t] = acc[t] * scale_old + w_new * __ldg(&vrow[idx]);
        }
        m = m2;
    }
    float inv = 1.0f / sum;
    float* orow = output + (size_t)row * d;
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        if (idx < d) orow[idx] = acc[t] * inv;
    }
}

int main() {
    // perf shape
    std::vector<int> lengths;
    for (int rep = 0; rep < 4; rep++)
        for (int l : {128, 256, 384, 192, 320, 256, 224, 288}) lengths.push_back(l);
    int S = (int)lengths.size();
    int T = 0;
    for (int l : lengths) T += l;
    const int d = 64;
    std::vector<int> cu(S + 1, 0);
    for (int s = 0; s < S; s++) cu[s + 1] = cu[s] + lengths[s];
    size_t n = (size_t)T * d;
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> Q(n), K(n), V(n);
    for (auto& v : Q) v = nd(rng);
    for (auto& v : K) v = nd(rng);
    for (auto& v : V) v = nd(rng);
    float *dQ, *dK, *dV, *dO;
    int* dCU;
    cudaMalloc(&dQ, n * 4); cudaMalloc(&dK, n * 4); cudaMalloc(&dV, n * 4);
    cudaMalloc(&dO, n * 4); cudaMalloc(&dCU, cu.size() * 4);
    cudaMemcpy(dQ, Q.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dK, K.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dCU, cu.data(), cu.size() * 4, cudaMemcpyHostToDevice);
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
        printf("%-40s %.4f ms\n", name, ms / iters);
    };
    size_t smem = (S + 1) * 4;
    {
        int rpb = 8;
        dim3 grid((T + rpb - 1) / rpb, 1);
        time("v1 warp-per-row 8 rows/block (shipped)", [&](int) {
            va_kernel<<<grid, rpb * 32, smem>>>(dQ, dK, dV, dCU, dO, T, d, S);
        });
    }
    {
        int rpb = 16;
        dim3 grid((T + rpb - 1) / rpb, 1);
        time("v2 warp-per-row 16 rows/block", [&](int) {
            va_kernel<<<grid, rpb * 32, smem>>>(dQ, dK, dV, dCU, dO, T, d, S);
        });
    }
    {
        int rpb = 8;
        dim3 grid((T + rpb - 1) / rpb, 1);
        time("v3 warp-per-row + __ldg", [&](int) {
            va_ldg_kernel<<<grid, rpb * 32, smem>>>(dQ, dK, dV, dCU, dO, T, d, S);
        });
    }
    // cross-check
    {
        std::vector<float> o1(n), o2(n);
        va_kernel<<<(T + 7) / 8, 256, smem>>>(dQ, dK, dV, dCU, dO, T, d, S);
        cudaMemcpy(o1.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        va_ldg_kernel<<<(T + 7) / 8, 256, smem>>>(dQ, dK, dV, dCU, dO, T, d, S);
        cudaMemcpy(o2.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        float maxd = 0;
        for (size_t j = 0; j < n; j++) maxd = fmaxf(maxd, fabsf(o1[j] - o2[j]));
        printf("v1 vs v3 max diff: %g\n", maxd);
    }
    return 0;
}
