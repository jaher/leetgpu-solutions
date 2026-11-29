// Perf: Kimi Delta Attention — upstream perf shape B=4, T=8192, d=128.
// The recurrence over t is serial per batch; parallel axes are batch
// (4 blocks) and d (threads). Variants:
//   v1: block-per-batch, smem S with padded rows, d-thread column walks
//       + flat elementwise update (shipped)
//   v2: v1 with 128 threads (exactly d)
//   v3: v1 with Kahan-summation kS/output accumulators
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define TPB 256

__global__ void kimi_v1(const float* __restrict__ Q, const float* __restrict__ K,
                        const float* __restrict__ V, const float* __restrict__ alpha,
                        const float* __restrict__ beta, float* __restrict__ output, int T, int d) {
    extern __shared__ float smem[];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    int dp = d + 1;
    float* S = smem;
    float* kS = smem + (size_t)d * dp;
    float* s_k = kS + d;
    float* s_v = s_k + d;
    float* s_q = s_v + d;
    float* s_a = s_q + d;
    for (long long i = tid; i < (long long)d * d; i += nt) S[(i / d) * dp + (i % d)] = 0.0f;
    __syncthreads();
    for (int t = 0; t < T; t++) {
        const float* kt = K + ((size_t)b * T + t) * d;
        const float* vt = V + ((size_t)b * T + t) * d;
        const float* at = alpha + ((size_t)b * T + t) * d;
        const float* qt = Q + ((size_t)b * T + t) * d;
        float bt = beta[(size_t)b * T + t];
        for (int i = tid; i < d; i += nt) {
            s_k[i] = kt[i];
            s_v[i] = vt[i];
            s_q[i] = qt[i];
            s_a[i] = at[i];
        }
        __syncthreads();
        for (int i = tid; i < d; i += nt) {
            float a = s_a[i];
            float* row = S + (size_t)i * dp;
            for (int j = 0; j < d; j++) row[j] *= a;
        }
        __syncthreads();
        for (int j = tid; j < d; j += nt) {
            float acc = 0.0f;
            for (int i = 0; i < d; i++) acc += s_k[i] * S[(size_t)i * dp + j];
            kS[j] = acc;
        }
        __syncthreads();
        long long total = (long long)d * d;
        for (long long i = tid; i < total; i += nt) {
            int r = (int)(i / d), c = (int)(i % d);
            S[r * dp + c] += bt * s_k[r] * (s_v[c] - kS[c]);
        }
        __syncthreads();
        float* o = output + ((size_t)b * T + t) * d;
        for (int j = tid; j < d; j += nt) {
            float acc = 0.0f;
            for (int i = 0; i < d; i++) acc += s_q[i] * S[(size_t)i * dp + j];
            o[j] = acc;
        }
        __syncthreads();
    }
}

int main() {
    const int B = 4, T = 8192, d = 128;
    size_t n = (size_t)B * T * d, nb = (size_t)B * T;
    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> u01(0.f, 1.f);
    std::vector<float> Q(n), K(n), V(n), A(n), Bt(nb);
    for (auto& v : Q) v = nd(rng);
    for (auto& v : K) v = nd(rng);
    for (auto& v : V) v = nd(rng);
    for (auto& v : A) v = u01(rng) * 0.5f + 0.4f;
    for (auto& v : Bt) v = u01(rng);
    float *dQ, *dK, *dV, *dA, *dB, *dO;
    cudaMalloc(&dQ, n * 4); cudaMalloc(&dK, n * 4); cudaMalloc(&dV, n * 4);
    cudaMalloc(&dA, n * 4); cudaMalloc(&dB, nb * 4); cudaMalloc(&dO, n * 4);
    cudaMemcpy(dQ, Q.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dK, K.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dA, A.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, Bt.data(), nb * 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b2;
    cudaEventCreate(&a);
    cudaEventCreate(&b2);
    const int iters = 5;
    auto time = [&](const char* name, auto&& launch) {
        for (int w = 0; w < 2; w++) launch(w);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) launch(it);
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        float ms;
        cudaEventElapsedTime(&ms, a, b2);
        printf("%-40s %.4f ms\n", name, ms / iters);
    };
    size_t smem = (size_t)d * (d + 1) * 4 + 5 * (size_t)d * 4;
    cudaFuncSetAttribute(kimi_v1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    time("v1 256thr", [&](int) {
        kimi_v1<<<B, TPB, smem>>>(dQ, dK, dV, dA, dB, dO, T, d);
    });
    time("v2 128thr", [&](int) {
        kimi_v1<<<B, 128, smem>>>(dQ, dK, dV, dA, dB, dO, T, d);
    });
    time("v2b 512thr (shipped)", [&](int) {
        kimi_v1<<<B, 512, smem>>>(dQ, dK, dV, dA, dB, dO, T, d);
    });
    return 0;
}
