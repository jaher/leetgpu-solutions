// GB10 benchmark: H=128, S=4096, rank=512, d=128, rope=64 (DeepSeek-V3 decode
// shape). kv_cache = 4096·576·4 = 9.4 MB; output 64 KB.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>

extern "C" void solve(const float* q, const float* kv_cache, const float* W_UK, const float* W_UV,
                      float* output, int num_heads, int seq_len, int kv_lora_rank, int head_dim,
                      int rope_dim);

int main() {
    int H = 128, S = 4096, rank = 512, d = 128, rope = 64;
    std::mt19937 rng(114);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    size_t qn = (size_t)H * (d + rope), kn = (size_t)S * (rank + rope);
    size_t ukn = (size_t)H * d * rank, uvn = (size_t)H * rank * d;
    std::vector<float> q(qn), kv(kn), WUK(ukn), WUV(uvn), O((size_t)H * d);
    for (auto& x : q) x = nd(rng);
    for (auto& x : kv) x = nd(rng);
    for (auto& x : WUK) x = 0.1f * nd(rng);
    for (auto& x : WUV) x = 0.1f * nd(rng);
    float *d_q, *d_kv, *d_uk, *d_uv, *d_o;
    cudaMalloc(&d_q, qn * 4); cudaMalloc(&d_kv, kn * 4);
    cudaMalloc(&d_uk, ukn * 4); cudaMalloc(&d_uv, uvn * 4);
    cudaMalloc(&d_o, O.size() * 4);
    cudaMemcpy(d_q, q.data(), qn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kv, kv.data(), kn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_uk, WUK.data(), ukn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_uv, WUV.data(), uvn * 4, cudaMemcpyHostToDevice);
    solve(d_q, d_kv, d_uk, d_uv, d_o, H, S, rank, d, rope);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_q, d_kv, d_uk, d_uv, d_o, H, S, rank, d, rope);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gflop = (2.0 * H * S * (rank + rope)          // scores
                  + 2.0 * H * S * rank                  // latent
                  + 2.0 * H * rank * d) / 1e9;          // W_UV projection
    double gbytes = (double)(kn + ukn + uvn) * 4 / 1e9;
    printf("BEST: %.3f ms  (%.1f GFLOP -> %.2f TFLOPS; %.2f GB -> %.0f GB/s)\n",
           best, gflop, gflop / best, gbytes, gbytes / best * 1000.0);
    return 0;
}
