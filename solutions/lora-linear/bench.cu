// GB10 benchmark: batch=256, d_in=d_out=4096, rank=64 (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* x, const float* W, const float* A, const float* B,
                      float* out, int batch, int d_in, int d_out, int rank, float lora_scale);
int main() {
    int batch = 256, di = 4096, do_ = 4096, r = 64;
    size_t nx = (size_t)batch*di, nw = (size_t)do_*di, na = (size_t)r*di, nb = (size_t)do_*r, no = (size_t)batch*do_;
    std::vector<float> x(nx), w(nw), a(na), b(nb);
    srand(4);
    for (auto& v : x) v = (rand() % 2001 - 1000) / 1000.0f * 0.015625f;
    for (auto& v : w) v = (rand() % 2001 - 1000) / 1000.0f * 0.015625f;
    for (auto& v : a) v = (rand() % 2001 - 1000) / 1000.0f * 0.015625f;
    for (auto& v : b) v = (rand() % 2001 - 1000) / 1000.0f * 0.015625f;
    float *d_x, *d_w, *d_a, *d_b, *d_o;
    cudaMalloc(&d_x, nx*4); cudaMalloc(&d_w, nw*4); cudaMalloc(&d_a, na*4);
    cudaMalloc(&d_b, nb*4); cudaMalloc(&d_o, no*4);
    cudaMemcpy(d_x, x.data(), nx*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), nw*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, a.data(), na*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b.data(), nb*4, cudaMemcpyHostToDevice);
    solve(d_x, d_w, d_a, d_b, d_o, batch, di, do_, r, 0.015625f);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int rr = 0; rr < 5; rr++) {
        cudaEventRecord(t0);
        solve(d_x, d_w, d_a, d_b, d_o, batch, di, do_, r, 0.015625f);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
    }
    double flops = 2.0 * batch * di * do_ + 2.0 * batch * di * r + 2.0 * batch * r * do_;
    printf("BEST: %.3f ms (%.1f GFLOP, %.2f TFLOPS)\n", best, flops/1e9, flops/best/1e9);
    return 0;
}
