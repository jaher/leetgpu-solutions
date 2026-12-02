// GB10 benchmark at the PROBLEM.md perf shape (5-rep best per run, 3 runs;
// measurement only — correctness is the suite's job). Generated 2026-12-02
// to close the M27 evidence gap (no recorded benchmark numbers).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* Q, const float* K, const float* V, float* output,
                      int num_q_heads, int num_kv_heads, int seq_len, int head_dim);
int main() {
    int num_q_heads = 32, num_kv_heads = 8, seq_len = 1024, head_dim = 128;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    size_t qn = (size_t)num_q_heads * seq_len * head_dim;
    size_t kvn = (size_t)num_kv_heads * seq_len * head_dim;
    std::vector<float> Q(qn), K(kvn), V(kvn), O(qn);
    for (auto& v : Q) v = nd(rng);
    for (auto& v : K) v = nd(rng);
    for (auto& v : V) v = nd(rng);
    float *d_q, *d_k, *d_v, *d_o;
    cudaMalloc(&d_q, qn * 4); cudaMalloc(&d_k, kvn * 4);
    cudaMalloc(&d_v, kvn * 4); cudaMalloc(&d_o, qn * 4);
    cudaMemcpy(d_q, Q.data(), qn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, K.data(), kvn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, V.data(), kvn * 4, cudaMemcpyHostToDevice);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_q, d_k, d_v, d_o, num_q_heads, num_kv_heads, seq_len, head_dim);
            cudaError_t e = cudaGetLastError();
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms = -1;
            if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    printf("BEST: %.4f ms\n", best);
    return 0;
}
