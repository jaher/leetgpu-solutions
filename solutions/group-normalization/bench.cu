// Perf: Group Normalization — upstream perf shape N=8, C=512, H=W=64,
// G=32 (group = 16 ch x 4096 = 65536 elems; 134MB X + 134MB Y).
// Variants:
//   v1: block-per-(n,g), Welford-free sum/sumsq two-pass (shipped)
//   v2: v1 with float4 (HW%4==0 → yes here: 64*64=4096)
//   v3: v2 with 512 threads
//   v4: v2 with rsqrtf vs sqrtf+divide (already rsqrtf — compare)
//   v5: Welford single-pass variants not applicable (two passes over X
//       are unavoidable anyway: normalize re-reads X)
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define BLOCK 256

__global__ void gn_scalar(const float* __restrict__ X, const float* __restrict__ gamma,
                          const float* __restrict__ beta, float* __restrict__ Y, int C, int H,
                          int W, int G, float eps) {
    int ng = blockIdx.x;
    int HW = H * W;
    int cg = C / G;
    int gsize = cg * HW;
    long long base = (long long)ng * gsize;
    int tid = threadIdx.x, nt = blockDim.x;
    float s = 0.0f, ss = 0.0f;
    for (long long i = tid; i < gsize; i += nt) {
        float v = X[base + i];
        s += v;
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    __shared__ float ws[32], wss[32];
    int warp = tid / 32, lane = tid & 31;
    if (lane == 0) {
        ws[warp] = s;
        wss[warp] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        float ts = 0, tss = 0;
        for (int w = 0; w < (nt + 31) / 32; w++) {
            ts += ws[w];
            tss += wss[w];
        }
        ws[0] = ts;
        wss[0] = tss;
    }
    __syncthreads();
    float mean = ws[0] / gsize;
    float inv = rsqrtf(wss[0] / gsize - mean * mean + eps);
    int g = ng % G;
    int c0 = g * cg;
    for (long long i = tid; i < gsize; i += nt) {
        int c = c0 + (int)(i / HW);
        Y[base + i] = (X[base + i] - mean) * inv * gamma[c] + beta[c];
    }
}

__global__ void gn_f4(const float* __restrict__ X, const float* __restrict__ gamma,
                      const float* __restrict__ beta, float* __restrict__ Y, int C, int H, int W,
                      int G, float eps) {
    int ng = blockIdx.x;
    int HW = H * W;
    int cg = C / G;
    int gsize = cg * HW;
    long long base = (long long)ng * gsize;
    int tid = threadIdx.x, nt = blockDim.x;
    const float4* x4 = (const float4*)(X + base);
    long long n4 = gsize / 4;
    float s = 0.0f, ss = 0.0f;
    for (long long i = tid; i < n4; i += nt) {
        float4 v = x4[i];
        s += v.x + v.y + v.z + v.w;
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    __shared__ float ws[32], wss[32];
    int warp = tid / 32, lane = tid & 31;
    if (lane == 0) {
        ws[warp] = s;
        wss[warp] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        float ts = 0, tss = 0;
        for (int w = 0; w < (nt + 31) / 32; w++) {
            ts += ws[w];
            tss += wss[w];
        }
        ws[0] = ts;
        wss[0] = tss;
    }
    __syncthreads();
    float mean = ws[0] / gsize;
    float inv = rsqrtf(wss[0] / gsize - mean * mean + eps);
    int g = ng % G;
    int c0 = g * cg;
    float4* y4 = (float4*)(Y + base);
    for (long long i = tid; i < n4; i += nt) {
        float4 v = x4[i];
        int c = c0 + (int)(i * 4 / HW);
        float gm = gamma[c], bt = beta[c];
        float4 r;
        r.x = (v.x - mean) * inv * gm + bt;
        r.y = (v.y - mean) * inv * gm + bt;
        r.z = (v.z - mean) * inv * gm + bt;
        r.w = (v.w - mean) * inv * gm + bt;
        y4[i] = r;
    }
}

int main() {
    const int N = 8, C = 512, H = 64, W = 64, G = 32;
    size_t n = (size_t)N * C * H * W;
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> ux(-3.f, 3.f), ug(0.5f, 1.5f), ub(-0.5f, 0.5f);
    std::vector<float> X(n), gamma(C), beta(C);
    for (auto& v : X) v = ux(rng);
    for (auto& v : gamma) v = ug(rng);
    for (auto& v : beta) v = ub(rng);
    float *dX, *dG, *dB, *dY;
    cudaMalloc(&dX, n * 4);
    cudaMalloc(&dG, C * 4);
    cudaMalloc(&dB, C * 4);
    cudaMalloc(&dY, n * 4);
    cudaMemcpy(dX, X.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dG, gamma.data(), C * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, beta.data(), C * 4, cudaMemcpyHostToDevice);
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
        float gb = n * 4.0f * 3 / 1e9f;  // X read x2 + Y write
        printf("%-36s %.4f ms  (%.0f GB/s eff)\n", name, ms / iters,
               gb / (ms / iters / 1000.f));
    };
    time("v1 scalar 256thr", [&](int) {
        gn_scalar<<<N * G, BLOCK>>>(dX, dG, dB, dY, C, H, W, G, 1e-5f);
    });
    time("v2 float4 256thr", [&](int) {
        gn_f4<<<N * G, BLOCK>>>(dX, dG, dB, dY, C, H, W, G, 1e-5f);
    });
    time("v3 float4 512thr (shipped)", [&](int) {
        gn_f4<<<N * G, 512>>>(dX, dG, dB, dY, C, H, W, G, 1e-5f);
    });
    // cross-check
    {
        std::vector<float> o1(n), o2(n);
        gn_scalar<<<N * G, BLOCK>>>(dX, dG, dB, dY, C, H, W, G, 1e-5f);
        cudaMemcpy(o1.data(), dY, n * 4, cudaMemcpyDeviceToHost);
        gn_f4<<<N * G, BLOCK>>>(dX, dG, dB, dY, C, H, W, G, 1e-5f);
        cudaMemcpy(o2.data(), dY, n * 4, cudaMemcpyDeviceToHost);
        float maxd = 0;
        for (size_t j = 0; j < n; j++) maxd = fmaxf(maxd, fabsf(o1[j] - o2[j]));
        printf("v1 vs v2 max diff: %g\n", maxd);
    }
    return 0;
}
