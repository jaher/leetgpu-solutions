// GB10 benchmark: kmeans at perf shape (k=5, 30 iters, n=10000) and stress
// (n=1000000, k=5, 30 iters).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* data_x, const float* data_y,
                      const float* initial_centroid_x, const float* initial_centroid_y,
                      int* labels, float* final_centroid_x, float* final_centroid_y,
                      int sample_size, int k, int max_iterations);
static double bench(int n, int k, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 5.f);
    std::vector<float> dx(n), dy(n), icx(k), icy(k), fcx(k), fcy(k);
    std::vector<int> lab(n);
    for (int i = 0; i < n; i++) {
        int cl = i % k;
        dx[i] = nd(rng) + (float)(cl * 10);
        dy[i] = nd(rng) + (float)(cl * 10);
    }
    for (int c = 0; c < k; c++) { icx[c] = (float)(c - k/2) * 4.0f; icy[c] = (float)(c % 3) * 2.0f; }
    float *d_x, *d_y, *d_icx, *d_icy, *d_fcx, *d_fcy;
    int* d_l;
    cudaMalloc(&d_x, n*4); cudaMalloc(&d_y, n*4);
    cudaMalloc(&d_icx, k*4); cudaMalloc(&d_icy, k*4);
    cudaMalloc(&d_fcx, k*4); cudaMalloc(&d_fcy, k*4);
    cudaMalloc(&d_l, n*4);
    cudaMemcpy(d_x, dx.data(), n*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, dy.data(), n*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_icx, icx.data(), k*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_icy, icy.data(), k*4, cudaMemcpyHostToDevice);
    solve(d_x, d_y, d_icx, d_icy, d_l, d_fcx, d_fcy, n, k, 30);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_x, d_y, d_icx, d_icy, d_l, d_fcx, d_fcy, n, k, 30);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
    }
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_icx); cudaFree(d_icy);
    cudaFree(d_fcx); cudaFree(d_fcy); cudaFree(d_l);
    return best;
}
int main() {
    std::mt19937 rng(20);
    printf("perf-shape n=10000 k=5:  BEST %.4f ms\n", bench(10000, 5, rng));
    printf("stress     n=1000000 k=5: BEST %.3f ms\n", bench(1000000, 5, rng));
    return 0;
}
