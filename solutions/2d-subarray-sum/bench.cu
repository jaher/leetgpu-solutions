// GB10 benchmark: 10000x10000 int32 (400 MB), rows 0..9998, cols 1..9999.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const int* input, int* output, int N, int M, int srow, int erow, int scol, int ecol);
int main() {
    int N = 10000, M = 10000;
    size_t n = (size_t)N * M;
    std::vector<int> in(n);
    srand(4);
    for (auto& x : in) x = rand() % 2001 - 1000;
    int *d_in, *d_out;
    cudaMalloc(&d_in, n * 4); cudaMalloc(&d_out, 4);
    cudaMemcpy(d_in, in.data(), n * 4, cudaMemcpyHostToDevice);
    int zero = 0; cudaMemcpy(d_out, &zero, 4, cudaMemcpyHostToDevice);
    solve(d_in, d_out, N, M, 0, 9998, 1, 9999);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaMemcpy(d_out, &zero, 4, cudaMemcpyHostToDevice);
        cudaEventRecord(t0);
        solve(d_in, d_out, N, M, 0, 9998, 1, 9999);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
    }
    // traffic: (erow-srow+1) rows x (ecol-scol+1) cols = 9999^2 ints ≈ 400 MB
    double bytes = 4.0 * 9999 * 9999;
    printf("BEST: %.3f ms (%.1f GB/s)\n", best, bytes / best / 1e6);
    return 0;
}
