// Perf: Softmax Attention Backward — upstream perf shape M=8192, N=4096,
// d=128 (5 contractions ≈ 43 GFLOP + 3 M×N buffers of 134MB each).
// Variants:
//   v1: regblock GEMMs (64x64, 4x4/thread) + warp-per-row softmax +
//       block-per-row dS (was "shipped" — this file carries its own kernel
//       copies; the shipped kernel in solution_common.cuh now adds the M02
//       float4 staging measured in the 2026-12-02 transcript sweep, which
//       this standalone copy does NOT include)
//   v2: v1 with the softmax pass writing exp and summing in one pass
//       (single pass over K per row: needs m — two passes kept; this
//       variant times a fused exp+write pass to measure pass cost)
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define TILE 64
#define RB 4

__global__ void gemm_kernel_benchv(const float* __restrict__ A, const float* __restrict__ B,
                            float* __restrict__ C, int M, int N, int K, int transA, int transB) {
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
                float av = 0.0f;
                if (r < M && c < K) av = transA ? A[(size_t)c * M + r] : A[(size_t)r * K + c];
                As[ty * RB + i][tx * RB + j] = av;
            }
        }
        for (int i = 0; i < RB; i++) {
            int r2 = kbase + ty * RB + i;
            for (int j = 0; j < RB; j++) {
                int c2 = col0 + j;
                float bv = 0.0f;
                if (r2 < K && c2 < N)
                    bv = transB ? B[(size_t)c2 * K + r2] : B[(size_t)r2 * N + c2];
                Bs[ty * RB + i][tx * RB + j] = bv;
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

__global__ void scale_softmax_kernel_benchv(float* __restrict__ S, int M, int N, float inv_scale) {
    int i = blockIdx.x;
    float* row = S + (size_t)i * N;
    int tid = threadIdx.x;
    float m = -INFINITY;
    for (int j = tid; j < N; j += blockDim.x) m = fmaxf(m, row[j] * inv_scale);
    for (int off = 16; off > 0; off >>= 1)
        m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
    __shared__ float ws[32];
    int warp = tid / 32, lane = tid & 31;
    if (lane == 0) ws[warp] = m;
    __syncthreads();
    if (tid == 0) {
        float mm = -INFINITY;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) mm = fmaxf(mm, ws[w]);
        ws[0] = mm;
    }
    __syncthreads();
    m = ws[0];
    float sum = 0.0f;
    for (int j = tid; j < N; j += blockDim.x) {
        float e = expf(row[j] * inv_scale - m);
        row[j] = e;
        sum += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) ws[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) s += ws[w];
        ws[0] = s;
    }
    __syncthreads();
    float inv = 1.0f / ws[0];
    for (int j = tid; j < N; j += blockDim.x) row[j] *= inv;
}

__global__ void ds_kernel_benchv(const float* __restrict__ dP, const float* __restrict__ P,
                          float* __restrict__ dS, int M, int N, float inv_scale) {
    int i = blockIdx.x;
    int tid = threadIdx.x;
    const float* dp = dP + (size_t)i * N;
    const float* p = P + (size_t)i * N;
    float part = 0.0f;
    for (int j = tid; j < N; j += blockDim.x) part += dp[j] * p[j];
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
    __shared__ float ws[32];
    int warp = tid / 32, lane = tid & 31;
    if (lane == 0) ws[warp] = part;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) s += ws[w];
        ws[0] = s;
    }
    __syncthreads();
    float rowsum = ws[0];
    float* ds = dS + (size_t)i * N;
    for (int j = tid; j < N; j += blockDim.x) ds[j] = (dp[j] * p[j] - p[j] * rowsum) * inv_scale;
}

static void launch_gemm(const float* A, const float* B, float* C, int M, int N, int K, int tA,
                        int tB) {
    dim3 grid((M + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    dim3 block(TILE / RB, TILE / RB);
    gemm_kernel_benchv<<<grid, block>>>(A, B, C, M, N, K, tA, tB);
}

int main() {
    const int M = 8192, N = 4096, d = 128;
    size_t nMN = (size_t)M * N, nMd = (size_t)M * d, nNd = (size_t)N * d;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> Q(nMd), K(nNd), V(nNd), dO(nMd);
    for (auto& v : Q) v = nd(rng);
    for (auto& v : K) v = nd(rng);
    for (auto& v : V) v = nd(rng);
    for (auto& v : dO) v = nd(rng);
    float *dQ_, *dK_, *dV_, *dDO, *dDQ, *dDK, *dDV, *dP, *dDP, *dDS;
    cudaMalloc(&dQ_, nMd * 4); cudaMalloc(&dK_, nNd * 4); cudaMalloc(&dV_, nNd * 4);
    cudaMalloc(&dDO, nMd * 4); cudaMalloc(&dDQ, nMd * 4); cudaMalloc(&dDK, nNd * 4);
    cudaMalloc(&dDV, nNd * 4);
    cudaMalloc(&dP, nMN * 4); cudaMalloc(&dDP, nMN * 4); cudaMalloc(&dDS, nMN * 4);
    cudaMemcpy(dQ_, Q.data(), nMd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dK_, K.data(), nNd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dV_, V.data(), nNd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dDO, dO.data(), nMd * 4, cudaMemcpyHostToDevice);
    float inv_scale = 1.0f / sqrtf((float)d);
    cudaEvent_t a, b2;
    cudaEventCreate(&a);
    cudaEventCreate(&b2);
    const int iters = 10;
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
    time("full backward (shipped)", [&](int) {
        launch_gemm(dQ_, dK_, dP, M, N, d, 0, 1);
        scale_softmax_kernel_benchv<<<M, 256>>>(dP, M, N, inv_scale);
        launch_gemm(dP, dDO, dDV, N, d, M, 1, 0);
        launch_gemm(dDO, dV_, dDP, M, N, d, 0, 1);
        ds_kernel_benchv<<<M, 256>>>(dDP, dP, dDS, M, N, inv_scale);
        launch_gemm(dDS, dK_, dDQ, M, d, N, 0, 0);
        launch_gemm(dDS, dQ_, dDK, N, d, M, 1, 0);
    });
    time("softmax P only (gemm+rowwise)", [&](int) {
        launch_gemm(dQ_, dK_, dP, M, N, d, 0, 1);
        scale_softmax_kernel_benchv<<<M, 256>>>(dP, M, N, inv_scale);
    });
    time("dV gemm only (P^T.dO)", [&](int) {
        launch_gemm(dP, dDO, dDV, N, d, M, 1, 0);
    });
    return 0;
}
