// GB10 benchmark: 2d conv at the perf shape (3072x3072, k=15) and
// 1024x1024, k=5. 5-rep best per run, 3 runs; reports ms + GFLOPS.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* input, const float* kernel, float* output,
                      int input_rows, int input_cols, int kernel_rows, int kernel_cols);
static void bench(int ir, int ic, int kr, int kc, const float* d_in, const float* d_k, float* d_out) {
    int OR = ir - kr + 1, OC = ic - kc + 1;
    solve(d_in, d_k, d_out, ir, ic, kr, kc);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_in, d_k, d_out, ir, ic, kr, kc);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("  kernel error: %s\n", cudaGetErrorString(e)); return; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    double gf = 2.0 * OR * OC * kr * kc / 1e9;
    printf("  %dx%d k=%dx%d: %.4f ms  (%.1f GFLOPS)\n", ir, ic, kr, kc, best, gf / (best / 1e3));
}
int main() {
    printf("2d-convolution bench:\n");
    std::mt19937 rng(2);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> in(3072 * 3072), k(15 * 15);
    for (auto& v : in) v = ud(rng);
    for (auto& v : k) v = ud(rng);
    float *d_in, *d_k, *d_out;
    cudaMalloc(&d_in, in.size() * 4); cudaMalloc(&d_k, k.size() * 4);
    cudaMalloc(&d_out, in.size() * 4);
    cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k.data(), k.size() * 4, cudaMemcpyHostToDevice);
    bench(3072, 3072, 15, 15, d_in, d_k, d_out);
    bench(1024, 1024, 5, 5, d_in, d_k, d_out);
    cudaFree(d_in); cudaFree(d_k); cudaFree(d_out);
    return 0;
}
