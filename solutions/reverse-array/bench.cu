// GB10 benchmark: in-place array reversal at the perf shape N=25,000,000
// (50 MB read + 50 MB write). Includes a ragged N (N % 4 != 0) for the T59
// bulk+tail check.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(float* input, int N);
int main() {
    for (int N : {25000000, 24999999}) {
        std::mt19937 rng(9);
        std::normal_distribution<float> nd(0, 1);
        std::vector<float> x(N);
        for (auto& v : x) v = nd(rng);
        float* d_x;
        cudaMalloc(&d_x, (size_t)N * 4);
        cudaMemcpy(d_x, x.data(), (size_t)N * 4, cudaMemcpyHostToDevice);
        solve(d_x, N);
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        float best = 1e9f;
        for (int r = 0; r < 10; r++) {
            // re-upload each timed run: the kernel is in-place
            cudaMemcpy(d_x, x.data(), (size_t)N * 4, cudaMemcpyHostToDevice);
            cudaEventRecord(t0);
            solve(d_x, N);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms;
            cudaEventElapsedTime(&ms, t0, t1);
            if (ms < best) best = ms;
        }
        std::vector<float> got(N);
        cudaMemcpy(got.data(), d_x, (size_t)N * 4, cudaMemcpyDeviceToHost);
        double worst = 0;
        for (int i = 0; i < N; i += 99991) {
            double e = fabs((double)got[i] - x[N - 1 - i]);
            if (e > worst) worst = e;
        }
        double gb = (double)N * 8 / 1e9;
        printf("N=%d: %.3f ms (%.0f GB/s), spot-worst err %g\n", N, best, gb / (best / 1e3),
               worst);
        cudaFree(d_x);
    }
    return 0;
}
