// GB10 benchmark: T=1024, K=N=4096, R=16, L=8 (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* x, const float* W, const float* A, const float* B,
                      const int* adapter_ids, float* y, int T, int K, int N, int R, int L,
                      float scale);
int main() {
    int T = 1024, K = 4096, N = 4096, R = 16, L = 8;
    std::vector<float> x((size_t)T * K), W((size_t)K * N), A((size_t)L * K * R), B((size_t)L * R * N), y((size_t)T * N);
    std::vector<int> ids(T);
    srand(33);
    for (auto& v : x) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : W) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : A) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : B) v = (rand() % 2001 - 1000) / 1000.0f;
    for (int t = 0; t < T; t++) ids[t] = (t % 3 == 0) ? -1 : rand() % L;
    float *d_x, *d_W, *d_A, *d_B, *d_y; int* d_ids;
    cudaMalloc(&d_x, x.size() * 4); cudaMalloc(&d_W, W.size() * 4);
    cudaMalloc(&d_A, A.size() * 4); cudaMalloc(&d_B, B.size() * 4);
    cudaMalloc(&d_y, y.size() * 4); cudaMalloc(&d_ids, T * 4);
    cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_W, W.data(), W.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_A, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B.data(), B.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, ids.data(), T * 4, cudaMemcpyHostToDevice);
    solve(d_x, d_W, d_A, d_B, d_ids, d_y, T, K, N, R, L, 0.5f);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_x, d_W, d_A, d_B, d_ids, d_y, T, K, N, R, L, 0.5f);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gf = 2.0 * T * K * (double)N / 1e9;
    printf("BEST: %.3f ms  (base %.1f GFLOP -> %.2f TFLOPS; LoRA O(T*K*R + T*R*N))\n",
           best, gf, gf / (best / 1000.0) / 1000.0);
    return 0;
}
