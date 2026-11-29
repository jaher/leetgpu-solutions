// Perf: Token Embedding Layer — upstream perf shape B=32, T=512, D=768
// (16384 rows, 12.6M outputs; embeddings 30000x768 = 92MB but only
// B*T=16384 rows touched = 50MB of gathers).
// Variants:
//   v1: block-per-row, smem-staged sum + stats + normalize (shipped)
//   v2: v1 with 512 threads
//   v3: v1 with float4 staging (D=768 → 192 float4s)
//   v4: no smem — re-read embeddings in each of the 3 phases
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define BLOCK 256

__global__ void te_v1(const int* __restrict__ tids, const int* __restrict__ pids,
                      const float* __restrict__ te, const float* __restrict__ pe,
                      const float* __restrict__ gm, const float* __restrict__ bt,
                      float* __restrict__ out, int T, int D, float eps) {
    extern __shared__ float sx[];
    int row = blockIdx.x;
    int b = row / T, t = row % T;
    int tid = threadIdx.x;
    int tok = tids[(size_t)b * T + t];
    int pos = pids[t];
    const float* t1 = te + (size_t)tok * D;
    const float* p1 = pe + (size_t)pos * D;
    for (int d = tid; d < D; d += BLOCK) sx[d] = t1[d] + p1[d];
    __syncthreads();
    float s = 0, ss = 0;
    for (int d = tid; d < D; d += BLOCK) {
        float v = sx[d];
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
        for (int w = 0; w < (BLOCK + 31) / 32; w++) {
            ts += ws[w];
            tss += wss[w];
        }
        ws[0] = ts;
        wss[0] = tss;
    }
    __syncthreads();
    float mean = ws[0] / D;
    float inv = rsqrtf(wss[0] / D - mean * mean + eps);
    float* o = out + (size_t)row * D;
    for (int d = tid; d < D; d += BLOCK) o[d] = (sx[d] - mean) * inv * gm[d] + bt[d];
}

// v3: float4 staging
__global__ void te_f4(const int* __restrict__ tids, const int* __restrict__ pids,
                      const float* __restrict__ te, const float* __restrict__ pe,
                      const float* __restrict__ gm, const float* __restrict__ bt,
                      float* __restrict__ out, int T, int D, float eps) {
    extern __shared__ float sx[];
    int row = blockIdx.x;
    int b = row / T, t = row % T;
    int tid = threadIdx.x;
    int tok = tids[(size_t)b * T + t];
    int pos = pids[t];
    const float4* t4 = (const float4*)(te + (size_t)tok * D);
    const float4* p4 = (const float4*)(pe + (size_t)pos * D);
    float4* s4 = (float4*)sx;
    int D4 = D / 4;
    for (int d = tid; d < D4; d += BLOCK) {
        float4 a = t4[d], bb = p4[d];
        s4[d] = make_float4(a.x + bb.x, a.y + bb.y, a.z + bb.z, a.w + bb.w);
    }
    __syncthreads();
    float s = 0, ss = 0;
    for (int d = tid; d < D4; d += BLOCK) {
        float4 v = s4[d];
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
        for (int w = 0; w < (BLOCK + 31) / 32; w++) {
            ts += ws[w];
            tss += wss[w];
        }
        ws[0] = ts;
        wss[0] = tss;
    }
    __syncthreads();
    float mean = ws[0] / D;
    float inv = rsqrtf(wss[0] / D - mean * mean + eps);
    float4* o4 = (float4*)(out + (size_t)row * D);
    for (int d = tid; d < D4; d += BLOCK) {
        float4 v = s4[d];
        int dd = d * 4;
        o4[d] = make_float4((v.x - mean) * inv * gm[dd] + bt[dd],
                            (v.y - mean) * inv * gm[dd + 1] + bt[dd + 1],
                            (v.z - mean) * inv * gm[dd + 2] + bt[dd + 2],
                            (v.w - mean) * inv * gm[dd + 3] + bt[dd + 3]);
    }
}

int main() {
    const int B = 32, T = 512, V = 30000, P = 2048, D = 768;
    size_t nbt = (size_t)B * T, nte = (size_t)V * D, npe = (size_t)P * D, no = nbt * D;
    std::mt19937 rng(0);
    std::uniform_int_distribution<int> ut(0, V - 1), up(0, P - 1);
    std::uniform_real_distribution<float> ue(-0.3f, 0.3f), ug(0.5f, 1.5f), ub(-0.5f, 0.5f);
    std::vector<int> tids(nbt), pids(T);
    std::vector<float> TE(nte), PE(npe), GM(D), BT(D);
    for (auto& v : tids) v = ut(rng);
    for (auto& v : pids) v = up(rng);
    for (auto& v : TE) v = ue(rng);
    for (auto& v : PE) v = ue(rng);
    for (auto& v : GM) v = ug(rng);
    for (auto& v : BT) v = ub(rng);
    int *dT, *dP;
    float *dTE, *dPE, *dGM, *dBT, *dO;
    cudaMalloc(&dT, nbt * 4);
    cudaMalloc(&dP, T * 4);
    cudaMalloc(&dTE, nte * 4);
    cudaMalloc(&dPE, npe * 4);
    cudaMalloc(&dGM, D * 4);
    cudaMalloc(&dBT, D * 4);
    cudaMalloc(&dO, no * 4);
    cudaMemcpy(dT, tids.data(), nbt * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dP, pids.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dTE, TE.data(), nte * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dPE, PE.data(), npe * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dGM, GM.data(), D * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dBT, BT.data(), D * 4, cudaMemcpyHostToDevice);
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
        printf("%-36s %.4f ms\n", name, ms / iters);
    };
    size_t smem = (size_t)D * 4;
    time("v1 block-per-row 256thr (shipped)", [&](int) {
        te_v1<<<nbt, BLOCK, smem>>>(dT, dP, dTE, dPE, dGM, dBT, dO, T, D, 1e-5f);
    });
    time("v2 512thr", [&](int) {
        te_v1<<<nbt, 512, smem>>>(dT, dP, dTE, dPE, dGM, dBT, dO, T, D, 1e-5f);
    });
    time("v3 float4 256thr", [&](int) {
        te_f4<<<nbt, BLOCK, smem>>>(dT, dP, dTE, dPE, dGM, dBT, dO, T, D, 1e-5f);
    });
    // cross-check
    {
        std::vector<float> o1(no), o2(no);
        te_v1<<<nbt, BLOCK, smem>>>(dT, dP, dTE, dPE, dGM, dBT, dO, T, D, 1e-5f);
        cudaMemcpy(o1.data(), dO, no * 4, cudaMemcpyDeviceToHost);
        te_f4<<<nbt, BLOCK, smem>>>(dT, dP, dTE, dPE, dGM, dBT, dO, T, D, 1e-5f);
        cudaMemcpy(o2.data(), dO, no * 4, cudaMemcpyDeviceToHost);
        float maxd = 0;
        for (size_t j = 0; j < no; j++) maxd = fmaxf(maxd, fabsf(o1[j] - o2[j]));
        printf("v1 vs v3 max diff: %g\n", maxd);
    }
    return 0;
}
