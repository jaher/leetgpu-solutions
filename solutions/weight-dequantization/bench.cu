// GB10 benchmark: weight dequantization at the perf shape 8192x8192, T=128
// (256 MB read + 256 MB write). Also T=100 (TILE_SIZE%4!=0 — the new
// per-component-scale float4 path, T59).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* X, const float* S, float* Y, int M, int N, int TILE_SIZE);
int main() {
    int M = 8192, N = 8192;
    size_t n = (size_t)M * N;
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0, 1);
    std::vector<float> X(n), Y(n);
    for (auto& v : X) v = nd(rng);
    float *dX, *dY;
    cudaMalloc(&dX, n * 4);
    cudaMalloc(&dY, n * 4);
    cudaMemcpy(dX, X.data(), n * 4, cudaMemcpyHostToDevice);
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    for (int T : {128, 100}) {
        int s_rows = (M + T - 1) / T, s_cols = (N + T - 1) / T;
        std::vector<float> S((size_t)s_rows * s_cols);
        std::uniform_real_distribution<float> sd(0.5f, 2.0f);
        for (auto& v : S) v = sd(rng);
        float* dS;
        cudaMalloc(&dS, S.size() * 4);
        cudaMemcpy(dS, S.data(), S.size() * 4, cudaMemcpyHostToDevice);
        solve(dX, dS, dY, M, N, T);
        float best = 1e9f;
        for (int r = 0; r < 10; r++) {
            cudaEventRecord(t0);
            solve(dX, dS, dY, M, N, T);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms;
            cudaEventElapsedTime(&ms, t0, t1);
            if (ms < best) best = ms;
        }
        cudaMemcpy(Y.data(), dY, n * 4, cudaMemcpyDeviceToHost);
        double worst = 0;
        for (size_t i = 0; i < n; i += 999983) {
            int m = (int)(i / N), col = (int)(i % N);
            float want = X[i] * S[(size_t)(m / T) * s_cols + col / T];
            worst = fmax(worst, fabs((double)Y[i] - want));
        }
        double gb = (double)n * 8 / 1e9;
        printf("T=%d: %.3f ms (%.0f GB/s), spot-worst err %g\n", T, best, gb / (best / 1e3),
               worst);
        cudaFree(dS);
    }
    cudaFree(dX);
    cudaFree(dY);
    return 0;
}
