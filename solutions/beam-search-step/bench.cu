// GB10 benchmark at the PROBLEM.md perf shape (5-rep best per run, 3 runs;
// measurement only — correctness is the suite's job). Generated 2026-12-02
// to close the M27 evidence gap (no recorded benchmark numbers).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* beam_scores, const float* token_logprobs,
                      float* new_beam_scores, int* parent_beam_indices, int* next_tokens,
                      int B, int K, int V);
int main() {
    int B = 16, K = 8, V = 50000;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> bs((size_t)B * K), tl((size_t)B * K * V), nbs((size_t)B * K);
    std::vector<int> pb((size_t)B * K), nt((size_t)B * K);
    for (auto& v : bs) v = nd(rng);
    for (auto& v : tl) v = nd(rng);
    float *d_bs, *d_tl, *d_nbs; int *d_pb, *d_nt;
    cudaMalloc(&d_bs, bs.size() * 4); cudaMalloc(&d_tl, tl.size() * 4);
    cudaMalloc(&d_nbs, nbs.size() * 4); cudaMalloc(&d_pb, pb.size() * 4);
    cudaMalloc(&d_nt, nt.size() * 4);
    cudaMemcpy(d_bs, bs.data(), bs.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tl, tl.data(), tl.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(d_pb, 0, pb.size() * 4); cudaMemset(d_nt, 0, nt.size() * 4);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_bs, d_tl, d_nbs, d_pb, d_nt, B, K, V);
            cudaError_t e = cudaGetLastError();
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms = -1;
            if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    printf("BEST: %.4f ms\n", best);
    return 0;
}
