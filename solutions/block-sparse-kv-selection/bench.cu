// GB10 benchmark: H=32, S=8192, d=128, bs=64, sel=32 (platform perf shape).
// 128 blocks, 32 kept → 2048 of 8192 positions read at full resolution.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int num_heads,
                      int seq_len, int head_dim, int block_size, int num_selected);

int main() {
    int H = 32, S = 8192, d = 128, bs = 64, sel = 32;
    std::mt19937 rng(119);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    size_t kn = (size_t)H * S * d;
    std::vector<float> Q((size_t)H * d), K(kn), V(kn), O((size_t)H * d);
    for (auto& x : Q) x = nd(rng);
    for (auto& x : K) x = nd(rng);
    for (auto& x : V) x = nd(rng);
    float *d_q, *d_k, *d_v, *d_o;
    cudaMalloc(&d_q, Q.size() * 4); cudaMalloc(&d_k, kn * 4);
    cudaMalloc(&d_v, kn * 4); cudaMalloc(&d_o, O.size() * 4);
    cudaMemcpy(d_q, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, K.data(), kn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, V.data(), kn * 4, cudaMemcpyHostToDevice);
    solve(d_q, d_k, d_v, d_o, H, S, d, bs, sel);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_q, d_k, d_v, d_o, H, S, d, bs, sel);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    // traffic: pool reads all of K once; attention reads sel/len of K+V
    double pool_gb = (double)kn * 4 / 1e9;
    double attn_gb = 2.0 * (double)H * sel * bs * d * 4 / 1e9;
    printf("BEST: %.3f ms  (pool %.2f GB + attn %.2f GB -> %.0f GB/s effective)\n",
           best, pool_gb, attn_gb, (pool_gb + attn_gb) / best * 1000.0);
    return 0;
}
