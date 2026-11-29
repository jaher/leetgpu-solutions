// GB10 benchmark: DiT block at perf shape B=4, T=1024 (~34 GFLOP).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* x, const float* c, const float* weights,
                      float* output, int batch_size, int seq_len);
int main() {
    int B = 4, T = 1024;
    std::mt19937 rng(116);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::uniform_real_distribution<float> udc(-2.0f, 2.0f);
    std::vector<float> x((size_t)B*T*512), c((size_t)B*512), w(4726272), o((size_t)B*T*512);
    for (auto& v : x) v = ud(rng);
    for (auto& v : c) v = udc(rng);
    for (auto& v : w) v = nd(rng);
    float *d_x, *d_c, *d_w, *d_o;
    cudaMalloc(&d_x, x.size()*4); cudaMalloc(&d_c, c.size()*4);
    cudaMalloc(&d_w, w.size()*4); cudaMalloc(&d_o, o.size()*4);
    cudaMemcpy(d_x, x.data(), x.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_c, c.data(), c.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), w.size()*4, cudaMemcpyHostToDevice);
    solve(d_x, d_c, d_w, d_o, B, T);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_x, d_c, d_w, d_o, B, T);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gf = (2.0*B*T*512.0*1536 + 4.0*B*8*T*T*64.0 + 2.0*B*T*512*512 +
                 2.0*B*T*512.0*2048 + 2.0*B*T*2048.0*512) / 1e9;
    printf("BEST: %.3f ms  (%.1f GFLOP -> %.2f TFLOPS)\n", best, gf, gf / (best / 1000.0) / 1000.0);
    return 0;
}
