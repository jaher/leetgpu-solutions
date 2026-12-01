// Perf: Causal Depthwise Conv1d — upstream perf shape B=8, L=2048, D=4096,
// K=4. 67M outputs, 268M MACs — bandwidth-bound (x read once, ~1GB traffic).
// Variants:
//   v1: scalar one-thread-per-output
//   v2: float4 (4 channels per thread) — shipped
//   v3: float4 + K unrolled (K=4 constexpr branch)
//   v4: scalar with __ldg on weight (fits L1/const cache: D*K = 64KB)
// Not applicable: shared-memory tiling of x (each x element is used by K
// consecutive output positions along l, but consecutive threads work on
// consecutive d — x reuse across threads only along l, which different
// blocks own); WMMA (elementwise depthwise op, no matrix dim to exploit).
#include <cuda_runtime.h>
#include <cstdio>
#include <random>
#include <vector>

extern "C" void solve(const float* x, const float* w, const float* bias, float* out, int B, int L, int D, int K);

__global__ void conv_scalar(const float* __restrict__ x, const float* __restrict__ w,
                            const float* __restrict__ bias, float* __restrict__ out, int B, int L,
                            int D, int K) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * L * D;
    if (i >= total) return;
    int d = (int)(i % D);
    int bl = (int)(i / D);
    int l = bl % L;
    int b = bl / L;
    float acc = bias[d];
    const float* wrow = w + (size_t)d * K;
    for (int k = 0; k < K; k++) {
        int src = l + k - (K - 1);
        if (src >= 0) acc += wrow[k] * x[((size_t)b * L + src) * D + d];
    }
    out[i] = acc;
}

__global__ void conv_f4(const float* __restrict__ x, const float* __restrict__ w,
                        const float* __restrict__ bias, float* __restrict__ out, int B, int L,
                        int D, int K) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long nbl = (long long)B * L;
    int nd4 = D / 4;
    if (i >= (long long)nbl * nd4) return;
    int d4 = (int)(i % nd4);
    int bl = (int)(i / nd4);
    int l = bl % L;
    int b = bl / L;
    const float4* xb4 = (const float4*)(x + (size_t)b * L * D);
    float4 acc = *((const float4*)bias + d4);
    for (int k = 0; k < K; k++) {
        int src = l + k - (K - 1);
        if (src >= 0) {
            float4 xv = xb4[(size_t)src * nd4 + d4];
            float4 wv;
            wv.x = w[(size_t)(4 * d4 + 0) * K + k];
            wv.y = w[(size_t)(4 * d4 + 1) * K + k];
            wv.z = w[(size_t)(4 * d4 + 2) * K + k];
            wv.w = w[(size_t)(4 * d4 + 3) * K + k];
            acc.x += wv.x * xv.x;
            acc.y += wv.y * xv.y;
            acc.z += wv.z * xv.z;
            acc.w += wv.w * xv.w;
        }
    }
    float4* o4 = (float4*)(out + (size_t)b * L * D + (size_t)l * D);
    o4[d4] = acc;
}

__global__ void conv_f4_k4(const float* __restrict__ x, const float* __restrict__ w,
                           const float* __restrict__ bias, float* __restrict__ out, int B, int L,
                           int D) {
    // K=4 specialized: taps src = l-3..l, weight[d, k] taps x[l+k-3]
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long nbl = (long long)B * L;
    int nd4 = D / 4;
    if (i >= (long long)nbl * nd4) return;
    int d4 = (int)(i % nd4);
    int bl = (int)(i / nd4);
    int l = bl % L;
    int b = bl / L;
    const float4* xb4 = (const float4*)(x + (size_t)b * L * D);
    float4 acc = *((const float4*)bias + d4);
    float wv[4][4];
    for (int k = 0; k < 4; k++)
        for (int j = 0; j < 4; j++) wv[k][j] = w[(size_t)(4 * d4 + j) * 4 + k];
    float4 x0, x1, x2, x3;
    x3 = xb4[(size_t)l * nd4 + d4];
    x2 = (l >= 1) ? xb4[(size_t)(l - 1) * nd4 + d4] : make_float4(0, 0, 0, 0);
    x1 = (l >= 2) ? xb4[(size_t)(l - 2) * nd4 + d4] : make_float4(0, 0, 0, 0);
    x0 = (l >= 3) ? xb4[(size_t)(l - 3) * nd4 + d4] : make_float4(0, 0, 0, 0);
    // weight[d,k] * x[l + k - 3]: k=0 → x0 (l-3), k=1 → x1, k=2 → x2, k=3 → x3
    acc.x += wv[0][0] * x0.x + wv[1][0] * x1.x + wv[2][0] * x2.x + wv[3][0] * x3.x;
    acc.y += wv[0][1] * x0.y + wv[1][1] * x1.y + wv[2][1] * x2.y + wv[3][1] * x3.y;
    acc.z += wv[0][2] * x0.z + wv[1][2] * x1.z + wv[2][2] * x2.z + wv[3][2] * x3.z;
    acc.w += wv[0][3] * x0.w + wv[1][3] * x1.w + wv[2][3] * x2.w + wv[3][3] * x3.w;
    float4* o4 = (float4*)(out + (size_t)b * L * D + (size_t)l * D);
    o4[d4] = acc;
}

__global__ void conv_scalar_ldg(const float* __restrict__ x, const float* __restrict__ w,
                                const float* __restrict__ bias, float* __restrict__ out, int B,
                                int L, int D, int K) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * L * D;
    if (i >= total) return;
    int d = (int)(i % D);
    int bl = (int)(i / D);
    int l = bl % L;
    int b = bl / L;
    float acc = __ldg(&bias[d]);
    for (int k = 0; k < K; k++) {
        int src = l + k - (K - 1);
        if (src >= 0) acc += __ldg(&w[(size_t)d * K + k]) * x[((size_t)b * L + src) * D + d];
    }
    out[i] = acc;
}

int main() {
    const int B = 8, L = 2048, D = 4096, K = 4;
    size_t n = (size_t)B * L * D;
    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> X(n), W((size_t)D * K), Bv(D);
    for (auto& v : X) v = nd(rng);
    for (auto& v : W) v = nd(rng);
    for (auto& v : Bv) v = nd(rng);
    float *dX, *dW, *dB, *dO;
    cudaMalloc(&dX, n * 4);
    cudaMalloc(&dW, (size_t)D * K * 4);
    cudaMalloc(&dB, D * 4);
    cudaMalloc(&dO, n * 4);
    cudaMemcpy(dX, X.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dW, W.data(), (size_t)D * K * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, Bv.data(), D * 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b2;
    cudaEventCreate(&a);
    cudaEventCreate(&b2);
    const int iters = 50;
    auto time = [&](const char* name, auto&& launch) {
        for (int w = 0; w < 5; w++) launch(w);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) launch(it);
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        float ms;
        cudaEventElapsedTime(&ms, a, b2);
        float gb = (n * 4.0f * 2 + D * K * 4) / 1e9f;  // x read + out write + w
        printf("%-34s %.4f ms  (%.1f GB/s)\n", name, ms / iters, gb / (ms / iters / 1000.f));
    };
    time("v1 scalar", [&](int) {
        conv_scalar<<<(int)((n + 255) / 256), 256>>>(dX, dW, dB, dO, B, L, D, K);
    });
    {
        long long n4 = (long long)B * L * (D / 4);
        time("v2 float4 (shipped)", [&](int) {
            conv_f4<<<(int)((n4 + 255) / 256), 256>>>(dX, dW, dB, dO, B, L, D, K);
        });
        time("v3 float4 K=4 specialized", [&](int) {
            conv_f4_k4<<<(int)((n4 + 255) / 256), 256>>>(dX, dW, dB, dO, B, L, D);
        });
    }
    time("v4 scalar + __ldg w/bias", [&](int) {
        conv_scalar_ldg<<<(int)((n + 255) / 256), 256>>>(dX, dW, dB, dO, B, L, D, K);
    });
    // correctness cross-check v2 vs v1
    {
        std::vector<float> o1(n), o2(n);
        conv_scalar<<<(int)((n + 255) / 256), 256>>>(dX, dW, dB, dO, B, L, D, K);
        cudaMemcpy(o1.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        long long n4 = (long long)B * L * (D / 4);
        conv_f4<<<(int)((n4 + 255) / 256), 256>>>(dX, dW, dB, dO, B, L, D, K);
        cudaMemcpy(o2.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        float maxd = 0;
        for (size_t j = 0; j < n; j++) maxd = fmaxf(maxd, fabsf(o1[j] - o2[j]));
        printf("v1 vs v2 max diff: %g\n", maxd);
    }
    // shipped solve (T59 bulk+tail kernel) at the perf shape
    time("shipped solve (bulk+tail)", [&](int) {
        solve(dX, dW, dB, dO, B, L, D, K);
    });
    return 0;
}
