// GB10 benchmark: N=1,000,000, M=5,000,000 (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const int* src, const int* dst, int* labels, int N, int M);
int main() {
    int N = 1000000, M = 5000000;
    std::vector<int> src(M), dst(M), lab(N);
    srand(9);
    for (int e = 0; e < M; e++) { src[e] = rand() % N; dst[e] = rand() % N; }
    int* d_src; cudaMalloc(&d_src, (size_t)M * 4);
    int* d_dst; cudaMalloc(&d_dst, (size_t)M * 4);
    int* d_lab; cudaMalloc(&d_lab, (size_t)N * 4);
    cudaMemcpy(d_src, src.data(), (size_t)M * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dst, dst.data(), (size_t)M * 4, cudaMemcpyHostToDevice);
    solve(d_src, d_dst, d_lab, N, M);   // warmup + iteration count probe
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_src, d_dst, d_lab, N, M);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    printf("BEST: %.3f ms  (edge array 40 MB read per hook pass)\n", best);
    return 0;
}
