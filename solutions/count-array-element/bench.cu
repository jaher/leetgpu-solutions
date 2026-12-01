// GB10 benchmark: count-array-element at the perf shape N=100,000,000,
// K=501,010 (absent at the value range -> count 0; 400 MB read).
// Includes a ragged N (N % 4 != 0) for the T59 check.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const int* input, int* output, int total, int K);
int main() {
    for (int total : {100000000, 99999999}) {
        std::mt19937 rng(43);
        std::uniform_int_distribution<int> d(1, 100001);
        std::vector<int> h(total);
        for (auto& v : h) v = d(rng);
        for (int i = 0; i < 1000; i++) h[i * 100] = 777;  // known count injection
        int* d_in = (int*)0;
        cudaMalloc(&d_in, (size_t)total * 4);
        cudaMemcpy(d_in, h.data(), (size_t)total * 4, cudaMemcpyHostToDevice);
        int* d_out;
        cudaMalloc(&d_out, 4);
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        float best = 1e9f;
        for (int r = 0; r < 5; r++) {
            int zero = 0;
            cudaMemcpy(d_out, &zero, 4, cudaMemcpyHostToDevice);
            cudaEventRecord(t0);
            solve(d_in, d_out, total, 501010);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms;
            cudaEventElapsedTime(&ms, t0, t1);
            if (ms < best) best = ms;
        }
        int zero2 = 0;
        cudaMemcpy(d_out, &zero2, 4, cudaMemcpyHostToDevice);
        solve(d_in, d_out, total, 501010);
        int got;
        cudaMemcpy(&got, d_out, 4, cudaMemcpyDeviceToHost);
        long long ref = 0;
        for (int i = 0; i < total; i++) ref += (h[i] == 501010) ? 1 : 0;
        double gb = (double)total * 4 / 1e9;
        printf("N=%d: %.3f ms (%.0f GB/s), got %lld want %lld %s\n", total, best,
               gb / (best / 1e3), (long long)got, ref,
               ((long long)got == ref) ? "OK" : "MISMATCH");
        cudaFree(d_in);
        cudaFree(d_out);
    }
    return 0;
}
