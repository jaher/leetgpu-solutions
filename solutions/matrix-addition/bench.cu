// GB10 benchmark: matrix addition at the perf shape N=4096 (4096x4096 =
// 16.7M elements, 200 MB traffic). Includes an odd-N case (N*N odd => tail
// path) for the bulk+tail check (T59).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* A, const float* B, float* C, int N);
int main() {
    for (int N : {4096, 4095}) {
        int total = N * N;
        std::mt19937 rng(9);
        std::normal_distribution<float> nd(0, 1);
        std::vector<float> a(total), b(total), c(total);
        for (auto& v : a) v = nd(rng);
        for (auto& v : b) v = nd(rng);
        float *d_a, *d_b, *d_c;
        cudaMalloc(&d_a, (size_t)total * 4);
        cudaMalloc(&d_b, (size_t)total * 4);
        cudaMalloc(&d_c, (size_t)total * 4);
        cudaMemcpy(d_a, a.data(), (size_t)total * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, b.data(), (size_t)total * 4, cudaMemcpyHostToDevice);
        solve(d_a, d_b, d_c, N);
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        float best = 1e9f;
        for (int r = 0; r < 10; r++) {
            cudaEventRecord(t0);
            solve(d_a, d_b, d_c, N);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms;
            cudaEventElapsedTime(&ms, t0, t1);
            if (ms < best) best = ms;
        }
        cudaMemcpy(c.data(), d_c, (size_t)total * 4, cudaMemcpyDeviceToHost);
        double worst = 0;
        for (int i = 0; i < total; i += 99991) {
            double e = fabs((double)c[i] - ((double)a[i] + b[i]));
            if (e > worst) worst = e;
        }
        double gb = (double)total * 4 * 3 / 1e9;
        printf("N=%d (%d elems): %.3f ms (%.0f GB/s), spot-worst err %g\n", N, total, best,
               gb / (best / 1e3), worst);
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
    }
    return 0;
}
