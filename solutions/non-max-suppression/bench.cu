// GB10 benchmark: N=16384 (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* boxes, const float* scores, int* keep, int N,
                      float iou_threshold);
int main() {
    int N = 16384;
    std::vector<float> b((size_t)N * 4), s(N);
    std::vector<int> keep(N);
    srand(51);
    for (int i = 0; i < N; i++) {
        int cx = rand() % 2000 - 1000, cy = rand() % 2000 - 1000;
        b[i*4] = cx; b[i*4+1] = cy; b[i*4+2] = cx + 50; b[i*4+3] = cy + 50;
        s[i] = (rand() % 10001) / 10000.0f;
    }
    float *d_b, *d_s; int* d_k;
    cudaMalloc(&d_b, b.size() * 4); cudaMalloc(&d_s, s.size() * 4); cudaMalloc(&d_k, N * 4);
    cudaMemcpy(d_b, b.data(), b.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, s.data(), s.size() * 4, cudaMemcpyHostToDevice);
    solve(d_b, d_s, d_k, N, 0.5f);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_b, d_s, d_k, N, 0.5f);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    std::vector<int> k(N);
    cudaMemcpy(k.data(), d_k, N * 4, cudaMemcpyDeviceToHost);
    int kept = 0;
    for (int v : k) kept += v;
    printf("BEST: %.3f ms  (kept %d of %d)\n", best, kept, N);
    return 0;
}
