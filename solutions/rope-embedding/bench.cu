// GB10 benchmark: RoPE at the perf shape (M = 1,048,576 rows, D = 128).
// 5-rep best per run, 3 runs; reports ms + GB/s (3 tables read + 1 write,
// 4 x 4 bytes/elt = 16 B/elt of row).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* Q, const float* cos_t, const float* sin_t, float* output,
                      int M, int D);
static void bench(int M, int D, const float* d_q, const float* d_c, const float* d_s, float* d_o) {
    solve(d_q, d_c, d_s, d_o, M, D);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_q, d_c, d_s, d_o, M, D);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    double gb = 4.0 * (size_t)M * D * 4 / 1e9;
    printf("  M=%d D=%d: %.4f ms  (%.1f GB/s)\n", M, D, best, gb / (best / 1e3));
}
int main() {
    printf("rope-embedding bench:\n");
    std::mt19937 rng(61);
    std::normal_distribution<float> nd(0.f, 1.f);
    int M = 1048576, D = 128;
    std::vector<float> Q((size_t)M * D), C((size_t)M * D), S((size_t)M * D);
    for (auto& v : Q) v = nd(rng);
    for (auto& v : C) v = nd(rng);
    for (auto& v : S) v = nd(rng);
    float *d_q, *d_c, *d_s, *d_o;
    cudaMalloc(&d_q, Q.size() * 4); cudaMalloc(&d_c, C.size() * 4);
    cudaMalloc(&d_s, S.size() * 4); cudaMalloc(&d_o, Q.size() * 4);
    cudaMemcpy(d_q, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_c, C.data(), C.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, S.data(), S.size() * 4, cudaMemcpyHostToDevice);
    bench(M, D, d_q, d_c, d_s, d_o);
    bench(65536, D, d_q, d_c, d_s, d_o);
    cudaFree(d_q); cudaFree(d_c); cudaFree(d_s); cudaFree(d_o);
    return 0;
}
