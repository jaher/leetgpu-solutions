// GB10 benchmark: boids step at perf shape N=10000 (1e8 distance evals).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* agents, float* agents_next, int n);
int main() {
    int n = 10000;
    std::mt19937 rng(14);
    std::uniform_real_distribution<float> ud(-20.0f, 20.0f);
    std::uniform_real_distribution<float> vd(-2.0f, 2.0f);
    std::vector<float> ag((size_t)n * 4);
    for (int i = 0; i < n; i++) {
        ag[4*i] = ud(rng); ag[4*i+1] = ud(rng);
        ag[4*i+2] = vd(rng); ag[4*i+3] = vd(rng);
    }
    float *d_in, *d_out;
    cudaMalloc(&d_in, (size_t)n * 16); cudaMalloc(&d_out, (size_t)n * 16);
    cudaMemcpy(d_in, ag.data(), (size_t)n * 16, cudaMemcpyHostToDevice);
    solve(d_in, d_out, n);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_in, d_out, n);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double ops = (double)n * n;   // distance evaluations
    printf("BEST: %.3f ms  (%.2f G distance evals -> %.2f Gevals/s)\n",
           best, ops / 1e9, ops / (best / 1000.0) / 1e9);
    return 0;
}
