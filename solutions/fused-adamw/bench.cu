// GB10 benchmark: N=16,777,216 (platform perf shape; 448 MB traffic).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(float* params, const float* grad, float* m, float* v, int N, float lr,
                      float beta1, float beta2, float eps, float weight_decay, int t);
int main() {
    int N = 16777216;
    std::vector<float> p(N), g(N), m(N), v(N);
    srand(6);
    for (int i = 0; i < N; i++) { p[i] = (rand() % 2000 - 1000) / 100.f; g[i] = (rand() % 2000 - 1000) / 100.f; m[i] = (rand() % 2000 - 1000) / 1000.f; v[i] = (rand() % 1000) / 1000.f; }
    float *d_p, *d_g, *d_m, *d_v;
    cudaMalloc(&d_p, N * 4); cudaMalloc(&d_g, N * 4); cudaMalloc(&d_m, N * 4); cudaMalloc(&d_v, N * 4);
    cudaMemcpy(d_p, p.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, g.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_m, m.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, v.data(), N * 4, cudaMemcpyHostToDevice);
    solve(d_p, d_g, d_m, d_v, N, 0.001f, 0.9f, 0.999f, 1e-8f, 0.01f, 1000);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_p, d_g, d_m, d_v, N, 0.001f, 0.9f, 0.999f, 1e-8f, 0.01f, 1000);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    printf("BEST: %.3f ms  (448 MB -> %.0f GB/s)\n", best, 448.0 / best);
    return 0;
}
