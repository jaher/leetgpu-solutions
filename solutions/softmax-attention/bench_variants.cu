// Round-4 variants for softmax-attention (measurement harness).
//   v0: shipped flash (warp per row, lane-per-key, smem K/V tiles)
//   v1: 8 warps/block (BR 8)
//   v2: materialized 3-kernel (warp-coop scores + row softmax + warp-per-m
//       PV — the ALiBi round-4 v4 pattern)
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

// (v0/v1 need the shipped kernel — link solution_sm121.cu and call solve()
// for baseline; variants reimplemented here.)
__global__ void sc_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                          float* scores, int M, int N, int d, float scale) {
    int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    long long total = (long long)M * N;
    long long stride = (long long)gridDim.x * (blockDim.x / 32);
    for (long long idx = warp; idx < total; idx += stride) {
        int m = (int)(idx / N);
        int n = (int)(idx % N);
        const float* q = Q + (size_t)m * d;
        const float* k = K + (size_t)n * d;
        float acc = 0.0f;
        for (int i = lane; i < d; i += 32) acc += q[i] * k[i];
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) scores[idx] = acc * scale;
    }
}
__global__ void sm_kernel(float* scores, int M, int N) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    float* row = scores + (size_t)m * N;
    float mx = row[0];
    for (int n = 1; n < N; n++) mx = fmaxf(mx, row[n]);
    float s = 0.0f;
    for (int n = 0; n < N; n++) { float e = __expf(row[n] - mx); row[n] = e; s += e; }
    float inv = 1.0f / s;
    for (int n = 0; n < N; n++) row[n] *= inv;
}
__global__ void pv_kernel(const float* __restrict__ p, const float* __restrict__ V,
                          float* __restrict__ output, int M, int N, int d) {
    int m = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (m >= M) return;
    for (int j0 = 0; j0 < d; j0 += 32) {
        if (j0 + lane >= d) break;
        float acc = 0.0f;
        for (int n = 0; n < N; n++)
            acc += p[(size_t)m * N + n] * V[(size_t)n * d + j0 + lane];
        output[(size_t)m * d + j0 + lane] = acc;
    }
}
int main() {
    int M = 512, N = 256, d = 128;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    size_t nq = (size_t)M * d, nk = (size_t)N * d, ns = (size_t)M * N;
    std::vector<float> Q(nq), K(nk), V(nk), O(nq);
    for (auto& v : Q) v = nd(rng);
    for (auto& v : K) v = nd(rng);
    for (auto& v : V) v = nd(rng);
    float *d_q, *d_k, *d_v, *d_o, *d_s;
    cudaMalloc(&d_q, nq * 4); cudaMalloc(&d_k, nk * 4);
    cudaMalloc(&d_v, nk * 4); cudaMalloc(&d_o, nq * 4); cudaMalloc(&d_s, ns * 4);
    cudaMemcpy(d_q, Q.data(), nq * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, K.data(), nk * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, V.data(), nk * 4, cudaMemcpyHostToDevice);
    float scale = 1.0f / sqrtf((float)d);
    double gf = 4.0 * M * N * d / 1e9;
    auto gate = [&](const char* name) {
        std::vector<float> got(d);
        cudaMemcpy(got.data(), d_o, d * 4, cudaMemcpyDeviceToHost);
        std::vector<float> srow(N);
        for (int n = 0; n < N; n++) {
            double acc = 0;
            for (int i = 0; i < d; i++) acc += (double)Q[i] * K[(size_t)n * d + i];
            srow[n] = acc * scale;
        }
        double mx = -1e30;
        for (int n = 0; n < N; n++) if (srow[n] > mx) mx = srow[n];
        double L = 0;
        for (int n = 0; n < N; n++) { srow[n] = exp(srow[n] - mx); L += srow[n]; }
        double worst = 0;
        for (int j = 0; j < d; j++) {
            double acc = 0;
            for (int n = 0; n < N; n++) acc += srow[n] / L * (double)V[(size_t)n * d + j];
            double dd = fabs(got[j] - acc) / (1e-4 + 1e-4 * fabs(acc));
            if (dd > worst) worst = dd;
        }
        printf("  %s gate m=0: worst %.4f %s\n", name, worst, worst <= 1 ? "OK" : "FAIL");
        return worst <= 1;
    };
    auto time = [&](const char* name, auto&& fn) {
        fn();
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  %-34s FAIL: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); return; }
        float best = 1e9f;
        for (int run = 0; run < 3; run++)
            for (int r = 0; r < 5; r++) {
                cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                cudaEventRecord(t0);
                fn();
                cudaEventRecord(t1); cudaEventSynchronize(t1);
                float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
            }
        printf("  %-34s %8.4f ms  (%7.1f GFLOPS)\n", name, best, gf / (best / 1e3));
    };
    int thr = 256;
    time("v2 materialized 3-kernel", [&] {
        sc_kernel<<<(int)((ns / 8 + 7) / 8), 8 * 32>>>(d_q, d_k, d_s, M, N, d, scale);
        sm_kernel<<<(M + thr - 1) / thr, thr>>>(d_s, M, N);
        pv_kernel<<<(M + 7) / 8, 8 * 32>>>(d_s, d_v, d_o, M, N, d);
        cudaDeviceSynchronize();
    });
    gate("v2");
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o); cudaFree(d_s);
    return 0;
}
