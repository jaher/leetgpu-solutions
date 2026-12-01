// GB10 benchmark: interleave at the perf shape N=25,000,000 (100 MB A + B
// read, 200 MB write). Includes a ragged N (N % 4 != 0) for the T59 check.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* A, const float* B, float* output, int N);
int main() {
    for (int N : {25000000, 24999999}) {
        std::mt19937 rng(9);
        std::normal_distribution<float> nd(0, 1);
        std::vector<float> a(N), b(N), out(2 * (size_t)N);
        for (auto& v : a) v = nd(rng);
        for (auto& v : b) v = nd(rng);
        float *d_a, *d_b, *d_out;
        cudaMalloc(&d_a, (size_t)N * 4);
        cudaMalloc(&d_b, (size_t)N * 4);
        cudaMalloc(&d_out, (size_t)N * 8);
        cudaMemcpy(d_a, a.data(), (size_t)N * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, b.data(), (size_t)N * 4, cudaMemcpyHostToDevice);
        solve(d_a, d_b, d_out, N);
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        float best = 1e9f;
        for (int r = 0; r < 10; r++) {
            cudaEventRecord(t0);
            solve(d_a, d_b, d_out, N);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms;
            cudaEventElapsedTime(&ms, t0, t1);
            if (ms < best) best = ms;
        }
        cudaMemcpy(out.data(), d_out, (size_t)N * 8, cudaMemcpyDeviceToHost);
        double worst = 0;
        for (int i = 0; i < N; i += 99991) {
            double e = fabs((double)out[2 * i] - a[i]) + fabs((double)out[2 * i + 1] - b[i]);
            if (e > worst) worst = e;
        }
        double gb = (double)N * 16 / 1e9;
        printf("N=%d: %.3f ms (%.0f GB/s), spot-worst err %g\n", N, best, gb / (best / 1e3),
               worst);
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_out);
    }
    return 0;
}
