// GB10 benchmark: BFS at perf shape 500x500, 15% density (connected, depth 998).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" int solve(const int* grid, int rows, int cols,
                     int start_row, int start_col, int end_row, int end_col);
int main() {
    int rows = 500, cols = 500;
    std::mt19937 rng(46);
    std::vector<int> g((size_t)rows * cols);
    for (auto& v : g) v = (rng() % 100 < 15) ? 1 : 0;
    g[0] = 0;
    g[(size_t)(rows-1) * cols + cols-1] = 0;
    int* d_g;
    cudaMalloc(&d_g, (size_t)rows * cols * 4);
    cudaMemcpy(d_g, g.data(), (size_t)rows * cols * 4, cudaMemcpyHostToDevice);
    int r = solve(d_g, rows, cols, 0, 0, rows-1, cols-1);
    printf("result: %d\n", r);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 5; run++) {
        cudaEventRecord(t0);
        solve(d_g, rows, cols, 0, 0, rows-1, cols-1);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", run, ms);
    }
    printf("BEST: %.3f ms\n", best);
    return 0;
}
