// Perf: Min-P Sampling — upstream perf shape B=64, V=128000 (8.2M floats,
// 33MB logits + 33MB probs). Variants:
//   v1: block-per-row, 3 passes (max, masked-exp+sum, normalize) with
//       scalar strided access (shipped baseline skeleton)
//   v2: v1 + float4 vectorized passes (V%4==0)
//   v3: v2 with 512 threads/block
//   v4: v1 with __ldg
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define BLOCK 256

__global__ void minp_v1(const float* __restrict__ logits, float* __restrict__ probs, float min_p,
                        int V) {
    int b = blockIdx.x;
    const float* row = logits + (size_t)b * V;
    float* out = probs + (size_t)b * V;
    int tid = threadIdx.x;
    float lmax = -INFINITY;
    for (int v = tid; v < V; v += BLOCK) lmax = fmaxf(lmax, row[v]);
    for (int off = 16; off > 0; off >>= 1)
        lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, off));
    __shared__ float warp_red[32];
    int warp = tid / 32, lane = tid & 31;
    if (lane == 0) warp_red[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        for (int w = 0; w < (BLOCK + 31) / 32; w++) m = fmaxf(m, warp_red[w]);
        warp_red[0] = m;
    }
    __syncthreads();
    float mx = warp_red[0];
    float part = 0.0f;
    for (int v = tid; v < V; v += BLOCK) {
        float e = expf(row[v] - mx);
        if (e < min_p) e = 0.0f;
        out[v] = e;
        part += e;
    }
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
    if (lane == 0) warp_red[warp] = part;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < (BLOCK + 31) / 32; w++) s += warp_red[w];
        warp_red[0] = s;
    }
    __syncthreads();
    float inv = 1.0f / warp_red[0];
    for (int v = tid; v < V; v += BLOCK) out[v] *= inv;
}

__global__ void minp_f4(const float* __restrict__ logits, float* __restrict__ probs, float min_p,
                        int V) {
    int b = blockIdx.x;
    const float4* row4 = (const float4*)(logits + (size_t)b * V);
    float4* out4 = (float4*)(probs + (size_t)b * V);
    int V4 = V / 4;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    float4 lmax4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    for (int v = tid; v < V4; v += nt) {
        float4 r = row4[v];
        lmax4.x = fmaxf(lmax4.x, r.x);
        lmax4.y = fmaxf(lmax4.y, r.y);
        lmax4.z = fmaxf(lmax4.z, r.z);
        lmax4.w = fmaxf(lmax4.w, r.w);
    }
    float lmax = fmaxf(fmaxf(lmax4.x, lmax4.y), fmaxf(lmax4.z, lmax4.w));
    for (int off = 16; off > 0; off >>= 1)
        lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, off));
    __shared__ float warp_red[32];
    int warp = tid / 32, lane = tid & 31;
    if (lane == 0) warp_red[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        for (int w = 0; w < (nt + 31) / 32; w++) m = fmaxf(m, warp_red[w]);
        warp_red[0] = m;
    }
    __syncthreads();
    float mx = warp_red[0];
    float part = 0.0f;
    for (int v = tid; v < V4; v += nt) {
        float4 r = row4[v];
        float4 e;
        e.x = expf(r.x - mx);
        e.y = expf(r.y - mx);
        e.z = expf(r.z - mx);
        e.w = expf(r.w - mx);
        if (e.x < min_p) e.x = 0.0f;
        if (e.y < min_p) e.y = 0.0f;
        if (e.z < min_p) e.z = 0.0f;
        if (e.w < min_p) e.w = 0.0f;
        out4[v] = e;
        part += e.x + e.y + e.z + e.w;
    }
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
    if (lane == 0) warp_red[warp] = part;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < (nt + 31) / 32; w++) s += warp_red[w];
        warp_red[0] = s;
    }
    __syncthreads();
    float inv = 1.0f / warp_red[0];
    for (int v = tid; v < V4; v += nt) {
        float4 e = out4[v];
        out4[v] = make_float4(e.x * inv, e.y * inv, e.z * inv, e.w * inv);
    }
}

__global__ void minp_ldg(const float* __restrict__ logits, float* __restrict__ probs, float min_p,
                         int V) {
    int b = blockIdx.x;
    const float* row = logits + (size_t)b * V;
    float* out = probs + (size_t)b * V;
    int tid = threadIdx.x;
    float lmax = -INFINITY;
    for (int v = tid; v < V; v += BLOCK) lmax = fmaxf(lmax, __ldg(&row[v]));
    for (int off = 16; off > 0; off >>= 1)
        lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, off));
    __shared__ float warp_red[32];
    int warp = tid / 32, lane = tid & 31;
    if (lane == 0) warp_red[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        for (int w = 0; w < (BLOCK + 31) / 32; w++) m = fmaxf(m, warp_red[w]);
        warp_red[0] = m;
    }
    __syncthreads();
    float mx = warp_red[0];
    float part = 0.0f;
    for (int v = tid; v < V; v += BLOCK) {
        float e = expf(__ldg(&row[v]) - mx);
        if (e < min_p) e = 0.0f;
        out[v] = e;
        part += e;
    }
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
    if (lane == 0) warp_red[warp] = part;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < (BLOCK + 31) / 32; w++) s += warp_red[w];
        warp_red[0] = s;
    }
    __syncthreads();
    float inv = 1.0f / warp_red[0];
    for (int v = tid; v < V; v += BLOCK) out[v] *= inv;
}

int main() {
    const int B = 64, V = 128000;
    size_t n = (size_t)B * V;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 2.f);
    std::vector<float> L(n);
    for (auto& v : L) v = nd(rng);
    float *dL, *dP;
    cudaMalloc(&dL, n * 4);
    cudaMalloc(&dP, n * 4);
    cudaMemcpy(dL, L.data(), n * 4, cudaMemcpyHostToDevice);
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
        float gb = n * 4.0f * 2 / 1e9f;
        printf("%-36s %.4f ms  (%.0f GB/s)\n", name, ms / iters, gb / (ms / iters / 1000.f));
    };
    time("v1 scalar 256thr", [&](int) {  // also near-tied; see transcript
        minp_v1<<<B, BLOCK>>>(dL, dP, 0.05f, V);
    });
    time("v2 float4 256thr", [&](int) {
        minp_f4<<<B, BLOCK>>>(dL, dP, 0.05f, V);
    });
    time("v3 float4 512thr", [&](int) {
        minp_f4<<<B, 512>>>(dL, dP, 0.05f, V);
    });
    time("v4 __ldg 256thr", [&](int) {
        minp_ldg<<<B, BLOCK>>>(dL, dP, 0.05f, V);
    });
    // cross-check
    {
        std::vector<float> o1(n), o2(n);
        minp_v1<<<B, BLOCK>>>(dL, dP, 0.05f, V);
        cudaMemcpy(o1.data(), dP, n * 4, cudaMemcpyDeviceToHost);
        minp_f4<<<B, BLOCK>>>(dL, dP, 0.05f, V);
        cudaMemcpy(o2.data(), dP, n * 4, cudaMemcpyDeviceToHost);
        float maxd = 0;
        for (size_t j = 0; j < n; j++) maxd = fmaxf(maxd, fabsf(o1[j] - o2[j]));
        printf("v1 vs v2 max diff: %g\n", maxd);
    }
    return 0;
}
