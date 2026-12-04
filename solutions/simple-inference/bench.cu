// GB10 benchmark: simple-inference (linear layer) at the harness perf
// shape (batch=1000, in=512, out=256, bias). 5-rep best per run, 3 runs.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* input, const float* weight, const float* bias,
                      float* output, int batch, int in_features, int out_features);
int main() {
    int batch = 1000, inf = 512, outf = 256;
    std::mt19937 rng(41);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> I((size_t)batch * inf), W((size_t)outf * inf), B(outf), O((size_t)batch * outf);
    for (auto& v : I) v = nd(rng);
    for (auto& v : W) v = nd(rng);
    for (auto& v : B) v = nd(rng);
    float *d_i, *d_w, *d_b, *d_o;
    cudaMalloc(&d_i, I.size() * 4); cudaMalloc(&d_w, W.size() * 4);
    cudaMalloc(&d_b, B.size() * 4); cudaMalloc(&d_o, O.size() * 4);
    cudaMemcpy(d_i, I.data(), I.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, W.data(), W.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, B.data(), B.size() * 4, cudaMemcpyHostToDevice);
    solve(d_i, d_w, d_b, d_o, batch, inf, outf);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_i, d_w, d_b, d_o, batch, inf, outf);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    double gf = 2.0 * batch * inf * outf / 1e9;
    printf("BEST: %.4f ms  (%.1f GFLOPS)\n", best, gf / (best / 1e3));
    return 0;
}
