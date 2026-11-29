// GB10 benchmark: batch=2, seq=4096, heads=32, hd=64, groups=4, sdim=128 (perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* x, const float* dt, const float* dt_bias, const float* A,
                      const float* B, const float* C, const float* D, const float* z, float* y,
                      int batch, int seq_len, int num_heads, int head_dim, int num_groups,
                      int state_dim);
int main() {
    int b = 2, seq = 4096, H = 32, P = 64, G = 4, N = 128;
    std::vector<float> x((size_t)b * seq * H * P), dt((size_t)b * seq * H), z((size_t)b * seq * H * P);
    std::vector<float> dtb(H), A(H), Dv(H), B((size_t)b * seq * G * N), C((size_t)b * seq * G * N);
    std::vector<float> y((size_t)b * seq * H * P);
    srand(53);
    for (auto& v : x) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : dt) v = (rand() % 10001 - 5000) / 1000.0f;
    for (auto& v : z) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : dtb) v = (rand() % 10001 - 5000) / 1000.0f;
    for (auto& v : A) v = -0.1f - (rand() % 1600) / 100.0f;
    for (auto& v : Dv) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : B) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : C) v = (rand() % 2001 - 1000) / 1000.0f;
    float *d_x, *d_dt, *d_dtb, *d_A, *d_B, *d_C, *d_D, *d_z, *d_y;
    cudaMalloc(&d_x, x.size()*4); cudaMalloc(&d_dt, dt.size()*4); cudaMalloc(&d_z, z.size()*4);
    cudaMalloc(&d_dtb, H*4); cudaMalloc(&d_A, H*4); cudaMalloc(&d_D, H*4);
    cudaMalloc(&d_B, B.size()*4); cudaMalloc(&d_C, C.size()*4); cudaMalloc(&d_y, y.size()*4);
    cudaMemcpy(d_x, x.data(), x.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dt, dt.data(), dt.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_z, z.data(), z.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dtb, dtb.data(), H*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_A, A.data(), H*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_D, Dv.data(), H*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B.data(), B.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, C.data(), C.size()*4, cudaMemcpyHostToDevice);
    solve(d_x, d_dt, d_dtb, d_A, d_B, d_C, d_D, d_z, d_y, b, seq, H, P, G, N);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_x, d_dt, d_dtb, d_A, d_B, d_C, d_D, d_z, d_y, b, seq, H, P, G, N);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    printf("BEST: %.3f ms  (64 independent (b,h) chains of 4096 dependent steps; ~6.4 GFLOP sequential)\n", best);
    return 0;
}
