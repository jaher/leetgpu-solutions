// GB10 benchmark: flat-vector softmax at the perf shape (N = 500,000) and
// N = 1<<24. 5-rep best per run, 3 runs; reports ms + GB/s (2N reads + N
// writes = 3 passes of 4N bytes... reported as effective bytes moved:
// pass1 reads N, pass2 reads N + writes N = 12 bytes/elt).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* input, float* output, int N);
static void bench(int N, const float* d_in, float* d_out) {
    solve(d_in, d_out, N);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_in, d_out, N);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("  kernel error: %s\n", cudaGetErrorString(e)); return; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    double bytes = 12.0 * N;
    printf("  N=%d: %.4f ms  (%.1f GB/s effective)\n", N, best, bytes / 1e9 / (best / 1e3));
}
int main() {
    printf("softmax bench:\n");
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    int maxN = 1 << 24;
    std::vector<float> in(maxN);
    for (auto& v : in) v = nd(rng);
    float *d_in, *d_out;
    cudaMalloc(&d_in, maxN * 4); cudaMalloc(&d_out, maxN * 4);
    cudaMemcpy(d_in, in.data(), maxN * 4, cudaMemcpyHostToDevice);
    bench(500000, d_in, d_out);
    bench(maxN, d_in, d_out);
    cudaFree(d_in); cudaFree(d_out);
    return 0;
}
