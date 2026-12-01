// GB10 benchmark: GELU at the perf shape N=50,000,000 (200 MB in+out).
// Includes an odd-N case to exercise the bulk+tail path (T59).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* input, float* output, int N);
int main() {
    for (int N : {50000000, 49999999}) {
        std::mt19937 rng(9);
        std::normal_distribution<float> nd(0, 1);
        std::vector<float> x(N), y(N);
        for (auto& v : x) v = nd(rng);
        float *d_x, *d_y;
        cudaMalloc(&d_x, (size_t)N * 4);
        cudaMalloc(&d_y, (size_t)N * 4);
        cudaMemcpy(d_x, x.data(), (size_t)N * 4, cudaMemcpyHostToDevice);
        solve(d_x, d_y, N);
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        float best = 1e9f;
        for (int r = 0; r < 10; r++) {
            cudaEventRecord(t0);
            solve(d_x, d_y, N);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms;
            cudaEventElapsedTime(&ms, t0, t1);
            if (ms < best) best = ms;
        }
        cudaMemcpy(y.data(), d_y, (size_t)N * 4, cudaMemcpyDeviceToHost);
        double worst = 0;
        for (int i = 0; i < N; i += 99991) {
            float want = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678118654752440f));
            double e = fabs((double)y[i] - want);
            if (e > worst) worst = e;
        }
        double gb = (double)N * 4 * 2 / 1e9;
        printf("N=%d: %.3f ms (%.0f GB/s), spot-worst err %g\n", N, best, gb / (best / 1e3),
               worst);
        cudaFree(d_x);
        cudaFree(d_y);
    }
    return 0;
}
