// GB10 benchmark: count-3d at 500^3 = 125M (500 MB read). Ragged total for T59.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const int* input, int* output, int N, int M, int K, int P);
int main() {
    struct C {
        int N, M, K;
        const char* name;
    };
    for (C c : {C{500, 500, 500, "500^3"}, C{499, 500, 500, "499x500x500 (ragged)"}}) {
        int total = c.N * c.M * c.K;
        std::mt19937 rng(45);
        std::uniform_int_distribution<int> d(1, 3);
        std::vector<int> h(total);
        for (auto& v : h) v = d(rng);
        int* d_in;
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
            solve(d_in, d_out, c.N, c.M, c.K, 2);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms;
            cudaEventElapsedTime(&ms, t0, t1);
            if (ms < best) best = ms;
        }
        int zero2 = 0;
        cudaMemcpy(d_out, &zero2, 4, cudaMemcpyHostToDevice);
        solve(d_in, d_out, c.N, c.M, c.K, 2);
        int got;
        cudaMemcpy(&got, d_out, 4, cudaMemcpyDeviceToHost);
        long long ref = 0;
        for (int i = 0; i < total; i++) ref += (h[i] == 2) ? 1 : 0;
        double gb = (double)total * 4 / 1e9;
        printf("%s: %.3f ms (%.0f GB/s), got %lld want %lld %s\n", c.name, best,
               gb / (best / 1e3), (long long)got, ref, ((long long)got == ref) ? "OK" : "MISMATCH");
        cudaFree(d_in);
        cudaFree(d_out);
    }
    return 0;
}
