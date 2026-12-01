// GB10 benchmark: rainbow table at the perf shape N=5,000,000, R=10.
// Includes a ragged N (N % 4 != 0) for the bulk+tail path (T59).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>
extern "C" void solve(const int* input, unsigned int* output, int N, int R);
static uint32_t fnv1a_ref(uint32_t x) {
    const uint32_t prime = 16777619u, basis = 2166136261u;
    uint32_t h = basis;
    for (int b = 0; b < 4; b++) {
        uint32_t byte = (x >> (b * 8)) & 0xFFu;
        h = (h ^ byte) * prime;
    }
    return h;
}
int main() {
    for (int N : {5000000, 4999999}) {
        std::mt19937 rng(42);
        std::uniform_int_distribution<int64_t> dist(0, 2147483647);
        std::vector<int> h(N);
        for (auto& v : h) v = (int)dist(rng);
        int *d_in;
        unsigned int *d_out;
        cudaMalloc(&d_in, (size_t)N * 4);
        cudaMalloc(&d_out, (size_t)N * 4);
        cudaMemcpy(d_in, h.data(), (size_t)N * 4, cudaMemcpyHostToDevice);
        solve(d_in, d_out, N, 10);
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        float best = 1e9f;
        for (int r = 0; r < 10; r++) {
            cudaEventRecord(t0);
            solve(d_in, d_out, N, 10);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms;
            cudaEventElapsedTime(&ms, t0, t1);
            if (ms < best) best = ms;
        }
        std::vector<unsigned int> got(N);
        cudaMemcpy(got.data(), d_out, (size_t)N * 4, cudaMemcpyDeviceToHost);
        double worst = 0;
        for (int i = 0; i < N; i += 99991) {
            uint32_t want = (uint32_t)h[i];
            for (int r = 0; r < 10; r++) want = fnv1a_ref(want);
            double e = fabs((double)got[i] - want);
            if (e > worst) worst = e;
        }
        double gb = (double)N * 8 / 1e9;
        printf("N=%d R=10: %.3f ms (%.0f GB/s), spot-worst err %g\n", N, best, gb / (best / 1e3),
               worst);
        cudaFree(d_in);
        cudaFree(d_out);
    }
    return 0;
}
