// GB10 benchmark: value clipping at the perf shape N=100,000 (tiny —
// launch-overhead-bound). Includes an odd-N case for the bulk+tail path (T59).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* input, float* output, float lo, float hi, int N);
int main() {
    for (int N : {100000, 99999}) {
        std::mt19937 rng(9);
        std::normal_distribution<float> nd(0, 30);
        std::vector<float> x(N), y(N);
        for (auto& v : x) v = nd(rng);
        float *d_x, *d_y;
        cudaMalloc(&d_x, (size_t)N * 4);
        cudaMalloc(&d_y, (size_t)N * 4);
        cudaMemcpy(d_x, x.data(), (size_t)N * 4, cudaMemcpyHostToDevice);
        solve(d_x, d_y, -51.24f, 39.51f, N);
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        float best = 1e9f;
        for (int r = 0; r < 50; r++) {
            cudaEventRecord(t0);
            solve(d_x, d_y, -51.24f, 39.51f, N);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms;
            cudaEventElapsedTime(&ms, t0, t1);
            if (ms < best) best = ms;
        }
        cudaMemcpy(y.data(), d_y, (size_t)N * 4, cudaMemcpyDeviceToHost);
        double worst = 0;
        for (int i = 0; i < N; i += 997) {
            float v = x[i] < -51.24f ? -51.24f : x[i];
            float want = v > 39.51f ? 39.51f : v;
            double e = fabs((double)y[i] - want);
            if (e > worst) worst = e;
        }
        printf("N=%d: %.4f ms, spot-worst err %g\n", N, best, worst);
        cudaFree(d_x);
        cudaFree(d_y);
    }
    return 0;
}
