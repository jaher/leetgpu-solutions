// GB10 benchmark: 500x500x500 int32 (500 MB), depth 11..498, rows 0..499,
// cols 0..499 (aligned span) and cols 1..498 (ragged span, T59 check).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const int* input, int* output, int N, int M, int K, int sdep, int edep,
                      int srow, int erow, int scol, int ecol);
int main() {
    int N = 500, M = 500, K = 500;
    size_t n = (size_t)N * M * K;
    std::vector<int> in(n);
    srand(4);
    for (auto& x : in) x = rand() % 2001 - 1000;
    int *d_in, *d_out;
    cudaMalloc(&d_in, n * 4);
    cudaMalloc(&d_out, 4);
    cudaMemcpy(d_in, in.data(), n * 4, cudaMemcpyHostToDevice);
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    struct C {
        int sc, ec;
        const char* name;
    };
    for (C c : {C{0, 499, "aligned span 500"},
                C{1, 498, "ragged span 498"}}) {
        int zero = 0;
        cudaMemcpy(d_out, &zero, 4, cudaMemcpyHostToDevice);
        solve(d_in, d_out, N, M, K, 11, 498, 0, 499, c.sc, c.ec);
        float best = 1e9f;
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_in, d_out, N, M, K, 11, 498, 0, 499, c.sc, c.ec);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms;
            cudaEventElapsedTime(&ms, t0, t1);
            if (ms < best) best = ms;
        }
        // correctness (long long, one row at a time)
        long long ref = 0;
        for (int d = 11; d <= 498; d++)
            for (int r2 = 0; r2 <= 499; r2++)
                for (int col = c.sc; col <= c.ec; col++) ref += in[((size_t)d * M + r2) * K + col];
        int zero2 = 0;
        cudaMemcpy(d_out, &zero2, 4, cudaMemcpyHostToDevice);
        solve(d_in, d_out, N, M, K, 11, 498, 0, 499, c.sc, c.ec);
        int got;
        cudaMemcpy(&got, d_out, 4, cudaMemcpyDeviceToHost);
        double bytes = (double)(498 - 11 + 1) * 500 * (c.ec - c.sc + 1) * 4;
        printf("%s: %.3f ms (%.0f GB/s), got %lld want %lld %s\n", c.name, best,
               bytes / best / 1e6, (long long)got, ref,
               ((long long)got == ref) ? "OK" : "MISMATCH");
    }
    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}
