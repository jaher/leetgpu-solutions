// GB10 benchmark: 32 seqs (4 prefill chunks q_len=512, ctx 512/1536/2560/4096;
// 28 decodes q_len=1, ctx 1024..4480 step 128), total_q=2076, Hq=32, Hkv=8,
// d=128, bs=16 (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>

extern "C" void solve(const float* Q, const float* K_cache, const float* V_cache,
                      const int* block_table, const int* context_lens, const int* cu_seqlens_q,
                      float* output, int num_seqs, int total_q, int num_q_heads, int num_kv_heads,
                      int head_dim, int block_size, int max_blocks_per_seq);

int main() {
    int Hq = 32, Hkv = 8, d = 128, bs = 16;
    std::vector<int> qlens, clens;
    for (int s = 0; s < 4; s++) qlens.push_back(512);
    clens = {512, 1536, 2560, 4096};
    for (int s = 0; s < 28; s++) { qlens.push_back(1); clens.push_back(1024 + 128 * s); }
    int ns = (int)qlens.size();
    int total_q = 0;
    std::vector<int> cuq = {0};
    for (int s = 0; s < ns; s++) { total_q += qlens[s]; cuq.push_back(total_q); }
    std::vector<int> needed;
    int maxb = 0;
    for (int s = 0; s < ns; s++) {
        int nb = (clens[s] + bs - 1) / bs;
        needed.push_back(nb);
        maxb = std::max(maxb, nb);
    }
    int used = 0;
    for (int s = 0; s < ns; s++) used += needed[s];
    int pool = used + std::max(2, used / 2);
    std::mt19937 rng(145);
    std::vector<int> perm(pool);
    for (int i = 0; i < pool; i++) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int> btable((size_t)ns * maxb);
    int nxt = 0;
    for (int s = 0; s < ns; s++) {
        for (int j = 0; j < needed[s]; j++) btable[(size_t)s * maxb + j] = perm[nxt + j];
        nxt += needed[s];
        for (int j = needed[s]; j < maxb; j++) btable[(size_t)s * maxb + j] = perm[(nxt + j) % pool];
    }
    size_t cn = (size_t)pool * bs * Hkv * d;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> Q((size_t)total_q * Hq * d), Kc(cn), Vc(cn), O((size_t)total_q * Hq * d);
    for (auto& x : Q) x = nd(rng);
    for (auto& x : Kc) x = nd(rng);
    for (auto& x : Vc) x = nd(rng);
    float *d_q, *d_k, *d_v, *d_o; int *d_bt, *d_cl, *d_cu;
    cudaMalloc(&d_q, Q.size() * 4); cudaMalloc(&d_k, cn * 4); cudaMalloc(&d_v, cn * 4);
    cudaMalloc(&d_o, O.size() * 4);
    cudaMalloc(&d_bt, btable.size() * 4); cudaMalloc(&d_cl, clens.size() * 4);
    cudaMalloc(&d_cu, cuq.size() * 4);
    cudaMemcpy(d_q, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, Kc.data(), cn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, Vc.data(), cn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bt, btable.data(), btable.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cl, clens.data(), clens.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cu, cuq.data(), cuq.size() * 4, cudaMemcpyHostToDevice);
    solve(d_q, d_k, d_v, d_bt, d_cl, d_cu, d_o, ns, total_q, Hq, Hkv, d, bs, maxb);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_q, d_k, d_v, d_bt, d_cl, d_cu, d_o, ns, total_q, Hq, Hkv, d, bs, maxb);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double flops = 0;
    for (int s = 0; s < ns; s++) {
        int n = qlens[s], L = clens[s];
        for (int i = 0; i < n; i++) {
            long long p = L - n + i + 1;      // attended positions
            flops += 2.0 * p * Hq * d * 2;    // scores + PV
        }
    }
    printf("BEST: %.3f ms  (%.1f GFLOP -> %.2f TFLOPS)\n", best, flops / 1e9, flops / 1e9 / best);
    return 0;
}
