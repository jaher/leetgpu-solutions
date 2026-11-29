// Perf: Layer Normalization — upstream perf shape N=65536, C=512 (134MB
// in + out). Variants:
//   v1: block-per-row, smem-staged (shipped)
//   v2: v1 with 512 threads
//   v3: no smem — re-read input in the normalize pass (tests whether the
//       smem staging is worth anything at this size)
//   v4: v1 with float4 staging (C=512 → 128 float4s)
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define BLOCK 256

__global__ void ln_v1(const float* __restrict__ in, const float* __restrict__ w,
                      const float* __restrict__ b, float* __restrict__ out, int C, float eps) {
    extern __shared__ float sx[];
    int row = blockIdx.x;
    const float* ip = in + (size_t)row * C;
    for (int c = threadIdx.x; c < C; c += BLOCK) sx[c] = ip[c];
    __syncthreads();
    float s = 0, ss = 0;
    for (int c = threadIdx.x; c < C; c += BLOCK) {
        float v = sx[c];
        s += v;
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    __shared__ float ws[32], wss[32];
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (lane == 0) {
        ws[warp] = s;
        wss[warp] = ss;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ts = 0, tss = 0;
        for (int q = 0; q < (BLOCK + 31) / 32; q++) {
            ts += ws[q];
            tss += wss[q];
        }
        ws[0] = ts;
        wss[0] = tss;
    }
    __syncthreads();
    float mean = ws[0] / C;
    float inv = rsqrtf(wss[0] / C - mean * mean + eps);
    float* o = out + (size_t)row * C;
    for (int c = threadIdx.x; c < C; c += BLOCK) o[c] = (sx[c] - mean) * inv * w[c] + b[c];
}

__global__ void ln_v3(const float* __restrict__ in, const float* __restrict__ w,
                      const float* __restrict__ b, float* __restrict__ out, int C, float eps) {
    int row = blockIdx.x;
    const float* ip = in + (size_t)row * C;
    float s = 0, ss = 0;
    for (int c = threadIdx.x; c < C; c += BLOCK) {
        float v = ip[c];
        s += v;
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    __shared__ float ws[32], wss[32];
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (lane == 0) {
        ws[warp] = s;
        wss[warp] = ss;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ts = 0, tss = 0;
        for (int q = 0; q < (BLOCK + 31) / 32; q++) {
            ts += ws[q];
            tss += wss[q];
        }
        ws[0] = ts;
        wss[0] = tss;
    }
    __syncthreads();
    float mean = ws[0] / C;
    float inv = rsqrtf(wss[0] / C - mean * mean + eps);
    float* o = out + (size_t)row * C;
    for (int c = threadIdx.x; c < C; c += BLOCK) o[c] = (ip[c] - mean) * inv * w[c] + b[c];
}

__global__ void ln_f4(const float* __restrict__ in, const float* __restrict__ w,
                      const float* __restrict__ b, float* __restrict__ out, int C, float eps) {
    extern __shared__ float sx[];
    int row = blockIdx.x;
    const float4* ip4 = (const float4*)(in + (size_t)row * C);
    float4* s4 = (float4*)sx;
    int C4 = C / 4;
    for (int c = threadIdx.x; c < C4; c += BLOCK) s4[c] = ip4[c];
    __syncthreads();
    float s = 0, ss = 0;
    for (int c = threadIdx.x; c < C4; c += BLOCK) {
        float4 v = s4[c];
        s += v.x + v.y + v.z + v.w;
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    __shared__ float ws[32], wss[32];
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (lane == 0) {
        ws[warp] = s;
        wss[warp] = ss;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ts = 0, tss = 0;
        for (int q = 0; q < (BLOCK + 31) / 32; q++) {
            ts += ws[q];
            tss += wss[q];
        }
        ws[0] = ts;
        wss[0] = tss;
    }
    __syncthreads();
    float mean = ws[0] / C;
    float inv = rsqrtf(wss[0] / C - mean * mean + eps);
    float4* o4 = (float4*)(out + (size_t)row * C);
    for (int c = threadIdx.x; c < C4; c += BLOCK) {
        float4 v = s4[c];
        int cc = c * 4;
        o4[c] = make_float4((v.x - mean) * inv * w[cc] + b[cc],
                            (v.y - mean) * inv * w[cc + 1] + b[cc + 1],
                            (v.z - mean) * inv * w[cc + 2] + b[cc + 2],
                            (v.w - mean) * inv * w[cc + 3] + b[cc + 3]);
    }
}

int main() {
    const int N = 65536, C = 512;
    size_t n = (size_t)N * C;
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> ux(-5.f, 10.f), uw(0.5f, 2.f), ub(-1.f, 1.f);
    std::vector<float> I(n), W(C), B(C);
    for (auto& v : I) v = ux(rng);
    for (auto& v : W) v = uw(rng);
    for (auto& v : B) v = ub(rng);
    float *dI, *dW, *dB, *dO;
    cudaMalloc(&dI, n * 4); cudaMalloc(&dW, C * 4); cudaMalloc(&dB, C * 4); cudaMalloc(&dO, n * 4);
    cudaMemcpy(dI, I.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dW, W.data(), C * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), C * 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b2;
    cudaEventCreate(&a);
    cudaEventCreate(&b2);
    const int iters = 20;
    auto time = [&](const char* name, auto&& launch) {
        for (int q = 0; q < 3; q++) launch(q);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) launch(it);
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        float ms;
        cudaEventElapsedTime(&ms, a, b2);
        float gb = n * 4.0f * 2 / 1e9f;
        printf("%-36s %.4f ms  (%.0f GB/s)\n", name, ms / iters, gb / (ms / iters / 1000.f));
    };
    size_t smem = (size_t)C * 4;
    time("v1 smem 256thr", [&](int) {
        ln_v1<<<N, BLOCK, smem>>>(dI, dW, dB, dO, C, 1e-5f);
    });
    time("v2 smem 512thr", [&](int) {
        ln_v1<<<N, 512, smem>>>(dI, dW, dB, dO, C, 1e-5f);
    });
    time("v3 no-smem 256thr", [&](int) {
        ln_v3<<<N, BLOCK>>>(dI, dW, dB, dO, C, 1e-5f);
    });
    time("v4 float4 256thr (shipped)", [&](int) {
        ln_f4<<<N, BLOCK, smem>>>(dI, dW, dB, dO, C, 1e-5f);
    });
    // cross-check
    {
        std::vector<float> o1(n), o2(n);
        ln_v1<<<N, BLOCK, smem>>>(dI, dW, dB, dO, C, 1e-5f);
        cudaMemcpy(o1.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        ln_f4<<<N, BLOCK, smem>>>(dI, dW, dB, dO, C, 1e-5f);
        cudaMemcpy(o2.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        float maxd = 0;
        for (size_t j = 0; j < n; j++) maxd = fmaxf(maxd, fabsf(o1[j] - o2[j]));
        printf("v1 vs v4 max diff: %g\n", maxd);
    }
    return 0;
}
