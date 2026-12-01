// GB10 benchmark: subarray sum at the perf shape N=100M, S=17651, E=98765431
// (324 MB read). Also a ragged range (len % 4 != 0) for the T59 check.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const int* input, int* output, int N, int S, int E);
int main() {
    const int N = 100000000;
    std::mt19937 rng(47);
    std::uniform_int_distribution<int> d(1, 11);
    std::vector<int> h(N);
    for (auto& v : h) v = d(rng);
    int* d_in = (int*)0;
    cudaMalloc(&d_in, (size_t)N * 4);
    cudaMemcpy(d_in, h.data(), (size_t)N * 4, cudaMemcpyHostToDevice);
    int* d_out;
    cudaMalloc(&d_out, 4);
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    struct C {
        int S, E;
        const char* name;
    };
    for (C c : {C{17651, 98765431, "perf S=17651 E=98765431"},
                C{0, 99999999, "ragged full len%4!=0"},
                C{17652, 98765430, "aligned S%4==0, len%4!=0"}}) {
        int zero = 0;
        cudaMemcpy(d_out, &zero, 4, cudaMemcpyHostToDevice);
        solve(d_in, d_out, N, c.S, c.E);
        float best = 1e9f;
        for (int r = 0; r < 10; r++) {
            int zero2 = 0;
            cudaMemcpy(d_out, &zero2, 4, cudaMemcpyHostToDevice);  // atomicAdd target
            cudaEventRecord(t0);
            solve(d_in, d_out, N, c.S, c.E);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms;
            cudaEventElapsedTime(&ms, t0, t1);
            if (ms < best) best = ms;
        }
        int zero3 = 0;
        cudaMemcpy(d_out, &zero3, 4, cudaMemcpyHostToDevice);
        solve(d_in, d_out, N, c.S, c.E);
        int got;
        cudaMemcpy(&got, d_out, 4, cudaMemcpyDeviceToHost);
        long long ref = 0;
        for (int i = c.S; i <= c.E; i++) ref += h[i];
        double gb = (double)(c.E - c.S + 1) * 4 / 1e9;
        printf("%s: %.3f ms (%.0f GB/s), got %d want %lld %s\n", c.name, best, gb / (best / 1e3),
               got, ref, ((long long)got == ref) ? "OK" : "MISMATCH");
    }
    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}
