// GB10 benchmark: batch=100000 (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const int* prompts, float* output, const float* weights, int batch_size);
int main() {
    int B = 100000;
    std::vector<int> p((size_t)B * 31);
    std::vector<float> out((size_t)B * 11 * 10), w = {0.8f, -0.05f, 1.2f, 0.7f, 1.5f, 0.9f, 0.3f, 2.0f, 1.0f, 1.0f};
    srand(31);
    for (size_t b = 0; b < B; b++)
        for (int i = 0; i < 10; i++) { p[b * 31 + 1 + i] = rand() % 10; p[b * 31 + 20 + i] = rand() % 10; }
    int *d_p; float *d_out, *d_w;
    cudaMalloc(&d_p, p.size() * 4); cudaMalloc(&d_out, out.size() * 4); cudaMalloc(&d_w, 40);
    cudaMemcpy(d_p, p.data(), p.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), 40, cudaMemcpyHostToDevice);
    solve(d_p, d_out, d_w, B);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_p, d_out, d_w, B);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    printf("BEST: %.3f ms  (100k elements x ~2k flops + 44 MB logits out)\n", best);
    return 0;
}
