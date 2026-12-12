// Perf: Fused QKV + RoPE + KV-cache update — upstream perf shape B=64,
// d_model=4096, H_q=32, H_kv=8, D=128, S_max=2048 (GEMM 64x4096x6144 =
// 3.2 GFLOP; scatter writes B*(H_q + 2*H_kv)*D = 393K floats).
// Variants:
//   v1: regblock GEMM + fused rope/scatter kernel (shipped)
//   v2: v1 with the rope/scatter at 512 threads
//   v3: separate q-rope, k-rope, v-copy kernels
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define TILE 64
#define RB 4

__global__ void gemm_kernel_benchv(const float* __restrict__ A, const float* __restrict__ B,
                            float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int ty = threadIdx.y, tx = threadIdx.x;
    int row0 = blockIdx.x * TILE + ty * RB;
    int col0 = blockIdx.y * TILE + tx * RB;
    float acc[RB][RB];
    for (int i = 0; i < RB; i++)
        for (int j = 0; j < RB; j++) acc[i][j] = 0.0f;
    int num_k = (K + TILE - 1) / TILE;
    for (int t = 0; t < num_k; t++) {
        int kbase = t * TILE;
        for (int i = 0; i < RB; i++) {
            int r = row0 + i;
            for (int j = 0; j < RB; j++) {
                int c = kbase + tx * RB + j;
                As[ty * RB + i][tx * RB + j] = (r < M && c < K) ? A[(size_t)r * K + c] : 0.0f;
            }
        }
        for (int i = 0; i < RB; i++) {
            int r2 = kbase + ty * RB + i;
            for (int j = 0; j < RB; j++) {
                int c2 = col0 + j;
                Bs[ty * RB + i][tx * RB + j] = (r2 < K && c2 < N) ? B[(size_t)r2 * N + c2] : 0.0f;
            }
        }
        __syncthreads();
        for (int kk = 0; kk < TILE; kk++) {
            float ar[RB], br[RB];
            for (int i = 0; i < RB; i++) ar[i] = As[ty * RB + i][kk];
            for (int j = 0; j < RB; j++) br[j] = Bs[kk][tx * RB + j];
            for (int i = 0; i < RB; i++)
                for (int j = 0; j < RB; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < RB; i++) {
        int r = row0 + i;
        if (r >= M) continue;
        for (int j = 0; j < RB; j++) {
            int c = col0 + j;
            if (c < N) C[(size_t)r * N + c] = acc[i][j];
        }
    }
}

__global__ void rope_scatter_kernel_benchv(const float* __restrict__ qkv,
                                    const float* __restrict__ cos_sin,
                                    const int* __restrict__ positions, float* __restrict__ Q_out,
                                    float* __restrict__ K_cache, float* __restrict__ V_cache,
                                    int d_model, int H_q, int H_kv, int D, int S_max) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int pos = positions[b];
    const float* cs = cos_sin + (size_t)pos * D;
    int half = D / 2;
    int qkv_stride = (H_q + 2 * H_kv) * D;
    const float* row = qkv + (size_t)b * qkv_stride;
    int total_pairs = (H_q + H_kv) * half;
    for (int idx = tid; idx < total_pairs; idx += blockDim.x) {
        int h = idx / half;
        int hh = idx % half;
        float cos = cs[hh];
        float sin = cs[hh + half];
        if (h < H_q) {
            float t1 = row[(size_t)h * D + hh];
            float t2 = row[(size_t)h * D + half + hh];
            float* o = Q_out + ((size_t)b * H_q + h) * D;
            o[hh] = t1 * cos - t2 * sin;
            o[hh + half] = t2 * cos + t1 * sin;
        } else {
            int hk = h - H_q;
            int koff = H_q * D;
            float t1 = row[koff + (size_t)hk * D + hh];
            float t2 = row[koff + (size_t)hk * D + half + hh];
            float* kc = K_cache + (((size_t)b * H_kv + hk) * S_max + pos) * D;
            kc[hh] = t1 * cos - t2 * sin;
            kc[hh + half] = t2 * cos + t1 * sin;
        }
    }
    int voff = (H_q + H_kv) * D;
    int vtotal = H_kv * D;
    for (int idx = tid; idx < vtotal; idx += blockDim.x) {
        int hk = idx / D;
        int dd = idx % D;
        V_cache[(((size_t)b * H_kv + hk) * S_max + pos) * D + dd] =
            row[voff + (size_t)hk * D + dd];
    }
}

// v3: separate kernels
__global__ void rope_q_kernel(const float* qkv, const float* cos_sin, const int* positions,
                              float* Q_out, int H_q, int H_kv, int D, int S_max) {
    int b = blockIdx.x;
    int idx = blockIdx.y * blockDim.x + threadIdx.x;
    int half = D / 2;
    if (idx >= H_q * half) return;
    int h = idx / half, hh = idx % half;
    int pos = positions[b];
    const float* cs = cos_sin + (size_t)pos * D;
    const float* row = qkv + (size_t)b * (H_q + 2 * H_kv) * D;
    float t1 = row[(size_t)h * D + hh];
    float t2 = row[(size_t)h * D + half + hh];
    float* o = Q_out + ((size_t)b * H_q + h) * D;
    o[hh] = t1 * cs[hh] - t2 * cs[hh + half];
    o[hh + half] = t2 * cs[hh] + t1 * cs[hh + half];
}

__global__ void rope_k_v_kernel(const float* qkv, const float* cos_sin, const int* positions,
                                float* K_cache, float* V_cache, int H_q, int H_kv, int D,
                                int S_max) {
    int b = blockIdx.x;
    int idx = blockIdx.y * blockDim.x + threadIdx.x;
    int half = D / 2;
    if (idx >= H_kv * half) return;
    int h = idx / half, hh = idx % half;
    int pos = positions[b];
    const float* cs = cos_sin + (size_t)pos * D;
    const float* row = qkv + (size_t)b * (H_q + 2 * H_kv) * D;
    int koff = H_q * D;
    float t1 = row[koff + (size_t)h * D + hh];
    float t2 = row[koff + (size_t)h * D + half + hh];
    float* kc = K_cache + (((size_t)b * H_kv + h) * S_max + pos) * D;
    kc[hh] = t1 * cs[hh] - t2 * cs[hh + half];
    kc[hh + half] = t2 * cs[hh] + t1 * cs[hh + half];
}

int main() {
    const int B = 64, dm = 4096, Hq = 32, Hkv = 8, D = 128, Smax = 2048;
    int N = (Hq + 2 * Hkv) * D;
    size_t nx = (size_t)B * dm, nw = (size_t)dm * N, ncs = (size_t)Smax * D;
    size_t nq = (size_t)B * Hq * D, nkv = (size_t)B * Hkv * Smax * D, nqkv = (size_t)B * N;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::uniform_int_distribution<int> up(0, Smax - 1);
    std::vector<float> X(nx), W(nw), CS(ncs);
    std::vector<int> P(B);
    for (auto& v : X) v = u(rng);
    for (auto& v : W) v = u(rng) * 0.05f;
    for (int s = 0; s < Smax; s++)
        for (int j = 0; j < D / 2; j++) {
            float freq = std::pow(10000.f, -2.f * j / D);
            float ang = s * freq;
            CS[(size_t)s * D + j] = std::cos(ang);
            CS[(size_t)s * D + D / 2 + j] = std::sin(ang);
        }
    for (auto& v : P) v = up(rng);
    float *dX, *dW, *dCS, *dKC, *dVC, *dQO, *dQKV;
    int* dP;
    cudaMalloc(&dX, nx * 4); cudaMalloc(&dW, nw * 4); cudaMalloc(&dCS, ncs * 4);
    cudaMalloc(&dKC, nkv * 4); cudaMalloc(&dVC, nkv * 4); cudaMalloc(&dQO, nq * 4);
    cudaMalloc(&dQKV, nqkv * 4); cudaMalloc(&dP, B * 4);
    cudaMemcpy(dX, X.data(), nx * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dW, W.data(), nw * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dCS, CS.data(), ncs * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dP, P.data(), B * 4, cudaMemcpyHostToDevice);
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
    auto full = [&](int nt) {
        dim3 grid((B + TILE - 1) / TILE, (N + TILE - 1) / TILE);
        dim3 block(TILE / RB, TILE / RB);
        gemm_kernel_benchv<<<grid, block>>>(dX, dW, dQKV, B, N, dm);
        rope_scatter_kernel_benchv<<<B, nt>>>(dQKV, dCS, dP, dQO, dKC, dVC, dm, Hq, Hkv, D, Smax);
    };
    time("v1 gemm + fused rope/scatter 256 (shipped)", [&](int) {
        full(256);
    });
    time("v2 fused rope/scatter 512", [&](int) {
        full(512);
    });
    time("v3 separate rope kernels", [&](int) {
        dim3 grid((B + TILE - 1) / TILE, (N + TILE - 1) / TILE);
        dim3 block(TILE / RB, TILE / RB);
        gemm_kernel_benchv<<<grid, block>>>(dX, dW, dQKV, B, N, dm);
        rope_q_kernel<<<dim3(B, (Hq * (D / 2) + 255) / 256), 256>>>(dQKV, dCS, dP, dQO, Hq, Hkv, D,
                                                                    Smax);
        rope_k_v_kernel<<<dim3(B, (Hkv * (D / 2) + 255) / 256), 256>>>(dQKV, dCS, dP, dKC, dVC,
                                                                       Hq, Hkv, D, Smax);
    });
    return 0;
}
