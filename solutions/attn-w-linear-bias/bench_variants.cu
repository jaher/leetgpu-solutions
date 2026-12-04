// Round-4 variants for attn-w-linear-bias (measurement harness).
//   v0: shipped (per-call malloc, 3 kernels, naive dot per (m,n))
//   v1: cached scores workspace (round-1 pattern)
//   v2: v1 + regblock QK^T (warp-cooperative scores: one WARP per (m,n)
//       pair, lanes stride d — the transpose-friendly form used by
//       causal-attention's warp rows) — replaces the 1-thread-dot
//   v3: v2 + weighted_sum as a regblock (one warp per (m, d-chunk))
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

__global__ void v0_scores(const float* Q, const float* K, float* scores, int M, int N,
                          int d, float inv_scale, float alpha) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * N;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int m = idx / N;
        int n = idx % N;
        const float* q = Q + (size_t)m * d;
        const float* k = K + (size_t)n * d;
        float acc = 0.0f;
        for (int i = 0; i < d; i++) acc += q[i] * k[i];
        scores[idx] = acc * inv_scale + alpha * (float)(m - n);
    }
}
__global__ void v0_softmax(float* scores, int M, int N) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    float* row = scores + (size_t)m * N;
    float mx = row[0];
    for (int n = 1; n < N; n++) mx = fmaxf(mx, row[n]);
    float s = 0.0f;
    for (int n = 0; n < N; n++) {
        float e = __expf(row[n] - mx);
        row[n] = e;
        s += e;
    }
    float inv = 1.0f / s;
    for (int n = 0; n < N; n++) row[n] *= inv;
}
__global__ void v0_wsum(const float* p, const float* V, float* output, int M, int N, int d) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * d;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int m = idx / d;
        int j = idx % d;
        float acc = 0.0f;
        for (int n = 0; n < N; n++) acc += p[(size_t)m * N + n] * V[(size_t)n * d + j];
        output[(size_t)m * d + j] = acc;
    }
}
// v2: warp-cooperative scores — one warp per (m,n): lanes stride d,
// shuffle-reduce, lane 0 writes. M*N warps = 4M warps / 8 per block =
// 512K blocks... too many; grid-stride over (m,n) pairs.
__global__ void v2_scores(const float* __restrict__ Q, const float* __restrict__ K,
                          float* scores, int M, int N, int d, float inv_scale, float alpha) {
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
        if (lane == 0) scores[idx] = acc * inv_scale + alpha * (float)(m - n);
    }
}
// v3: warp-per-(m, j-chunk) weighted sum: warp handles 32 output cols of
// one m; lanes stride N over the p row, V column broadcast... V column
// access is strided — instead: lane per n, accumulate into 32 partial
// sums via shuffles at the end. Each warp owns (m, j0..j0+31): lane reads
// p[m][n], V[n][j0+lane] — V rows coalesced across lanes ✓, p broadcast.
__global__ void v3_wsum(const float* __restrict__ p, const float* __restrict__ V,
                        float* output, int M, int N, int d) {
    int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int j0 = warp * 32;
    long long total = (long long)M * (d / 32);
    long long stride = (long long)gridDim.x * (blockDim.x / 32);
    for (long long idx = warp; idx < total; idx += stride) {
        int m = (int)(idx * 32 / max(1, 0));  // placeholder — compute properly
        (void)m;
    }
}
// v3 simpler: each warp handles one m; lanes cover j (d up to 1024 → 32
// lanes x 32 j-chunks); for each n: broadcast p[m][n], lanes accumulate
// V[n][lane*?]. Re-derive: out[m][j] = sum_n p[m][n]*V[n][j]. Warp per m:
// lane = j mod 32, j = lane + 32*g. For fixed g, lanes hold 32 j-values.
// Loop n: acc[lane] += p[m][n] * V[n][j0+lane] — V row read coalesced ✓.
__global__ void v3b_wsum(const float* __restrict__ p, const float* __restrict__ V,
                         float* output, int M, int N, int d) {
    int m = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (m >= M) return;
    for (int j0 = 0; j0 < d; j0 += 32) {
        float acc = 0.0f;
        for (int n = 0; n < N; n++)
            acc += p[(size_t)m * N + n] * V[(size_t)n * d + j0 + lane];
        output[(size_t)m * d + j0 + lane] = acc;
    }
}
int main() {
    int M = 2048, N = 2048, d = 1024;
    float alpha = 0.5f;
    std::mt19937 rng(55);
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
    float inv_scale = 1.0f / sqrtf((float)d);
    double gf = 4.0 * M * N * d / 1e9;
    // reference row 0 for gating
    auto gate = [&](const char* name) {
        std::vector<float> got(d);
        cudaMemcpy(got.data(), d_o, d * 4, cudaMemcpyDeviceToHost);
        // host ref for m=0, j=0..d-1: softmax over scores row 0 then dot V
        std::vector<float> srow(N);
        for (int n = 0; n < N; n++) {
            double acc = 0;
            for (int i = 0; i < d; i++) acc += (double)Q[i] * K[(size_t)n * d + i];
            srow[n] = (float)(acc * inv_scale + alpha * (0 - n));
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
    time("v0 shipped (malloc + naive dots)", [&] {
        float* scores;
        cudaMalloc(&scores, ns * 4);
        v0_scores<<<(int)((ns + thr - 1) / thr), thr>>>(d_q, d_k, scores, M, N, d, inv_scale, alpha);
        v0_softmax<<<(M + thr - 1) / thr, thr>>>(scores, M, N);
        v0_wsum<<<(int)(((size_t)M * d + thr - 1) / thr), thr>>>(scores, d_v, d_o, M, N, d);
        cudaDeviceSynchronize();
        cudaFree(scores);
    });
    gate("v0");
    time("v1 cached scores workspace", [&] {
        v0_scores<<<(int)((ns + thr - 1) / thr), thr>>>(d_q, d_k, d_s, M, N, d, inv_scale, alpha);
        v0_softmax<<<(M + thr - 1) / thr, thr>>>(d_s, M, N);
        v0_wsum<<<(int)(((size_t)M * d + thr - 1) / thr), thr>>>(d_s, d_v, d_o, M, N, d);
        cudaDeviceSynchronize();
    });
    gate("v1");
    time("v2 warp-cooperative scores", [&] {
        int wpb = 8;
        v2_scores<<<(int)((ns / wpb + wpb - 1) / wpb), wpb * 32>>>(d_q, d_k, d_s, M, N, d, inv_scale, alpha);
        v0_softmax<<<(M + thr - 1) / thr, thr>>>(d_s, M, N);
        v0_wsum<<<(int)(((size_t)M * d + thr - 1) / thr), thr>>>(d_s, d_v, d_o, M, N, d);
        cudaDeviceSynchronize();
    });
    gate("v2");
    time("v3 warp-per-m weighted sum", [&] {
        v0_scores<<<(int)((ns + thr - 1) / thr), thr>>>(d_q, d_k, d_s, M, N, d, inv_scale, alpha);
        v0_softmax<<<(M + thr - 1) / thr, thr>>>(d_s, M, N);
        v3b_wsum<<<(M + 7) / 8, 8 * 32>>>(d_s, d_v, d_o, M, N, d);
        cudaDeviceSynchronize();
    });
    gate("v3");
    time("v4 v2scores + v3b wsum combo", [&] {
        int wpb = 8;
        v2_scores<<<(int)((ns / wpb + wpb - 1) / wpb), wpb * 32>>>(d_q, d_k, d_s, M, N, d, inv_scale, alpha);
        v0_softmax<<<(M + thr - 1) / thr, thr>>>(d_s, M, N);
        v3b_wsum<<<(M + 7) / 8, 8 * 32>>>(d_s, d_v, d_o, M, N, d);
        cudaDeviceSynchronize();
    });
    gate("v4");
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o); cudaFree(d_s);
    return 0;
}
