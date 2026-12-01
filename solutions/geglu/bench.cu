// GB10 benchmark: GEGLU at the perf shape N=1,000,000 (4 MB in + 2 MB out;
// latency-dominated). Includes a ragged halfN case for the T59 check.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* input, float* output, int N);
int main() {
    for (int N : {1000000, 999998}) {  // 999998 -> halfN = 499999 (ragged)
        int halfN = N / 2;
        std::mt19937 rng(9);
        std::normal_distribution<float> nd(0, 1);
        std::vector<float> x(N), y(halfN);
        for (auto& v : x) v = nd(rng);
        float *d_x, *d_y;
        cudaMalloc(&d_x, (size_t)N * 4);
        cudaMalloc(&d_y, (size_t)halfN * 4);
        cudaMemcpy(d_x, x.data(), (size_t)N * 4, cudaMemcpyHostToDevice);
        solve(d_x, d_y, N);
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        float best = 1e9f;
        for (int r = 0; r < 50; r++) {
            cudaEventRecord(t0);
            solve(d_x, d_y, N);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms;
            cudaEventElapsedTime(&ms, t0, t1);
            if (ms < best) best = ms;
        }
        cudaMemcpy(y.data(), d_y, (size_t)halfN * 4, cudaMemcpyDeviceToHost);
        double worst = 0;
        for (int i = 0; i < halfN; i += 997) {
            float x1 = x[i], x2 = x[i + halfN];
            float want = x1 * (0.5f * x2 * (1.0f + erff(x2 * 0.70710678118654752440f)));
            double e = fabs((double)y[i] - want);
            if (e > worst) worst = e;
        }
        printf("N=%d: %.4f ms, spot-worst err %g\n", N, best, worst);
        cudaFree(d_x);
        cudaFree(d_y);
    }
    return 0;
}
