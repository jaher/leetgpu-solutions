// Spec: Paged chunked-prefill attention with GQA (hard)
// LeetGPU challenge 145: mixed batch (decodes + prefill chunks) over a paged
// KV cache. Query i of seq s at position L-n+i attends causally to tokens
// 0..p via block_table. GQA: KV head = h / (Hq/Hkv). Scores ±100 → max-sub.
// Reference: CPU double over sampled (token, head) pairs, full causal prefix
// via the paged layout. Tolerance 1e-3 + 1e-3 rel (platform atol/rtol).
// Perf: 32 seqs, total_q=2076, Hq=32, Hkv=8, d=128, bs=16.
// Signature: solve(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q,
//                  output, num_seqs, total_q, num_q_heads, num_kv_heads, head_dim,
//                  block_size, max_blocks_per_seq)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <tuple>
#include <algorithm>

extern "C" void solve(const float* Q, const float* K_cache, const float* V_cache,
                      const int* block_table, const int* context_lens, const int* cu_seqlens_q,
                      float* output, int num_seqs, int total_q, int num_q_heads, int num_kv_heads,
                      int head_dim, int block_size, int max_blocks_per_seq);

// mirror of the platform's generator: scattered blocks, padding entries,
// garbage slots past context_lens
static void gen_case(std::vector<float>& Q, std::vector<float>& Kc, std::vector<float>& Vc,
                     std::vector<int>& btable, std::vector<int>& ctxl,
                     std::vector<int>& cuq, const std::vector<int>& qlens,
                     const std::vector<int>& clens, int Hq, int Hkv, int d, int bs,
                     std::mt19937& rng, float q_scale, bool zero_q, bool fill9) {
    int ns = (int)qlens.size();
    int total_q = 0;
    cuq.clear(); cuq.push_back(0);
    for (int s = 0; s < ns; s++) { total_q += qlens[s]; cuq.push_back(total_q); }
    ctxl = clens;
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
    std::vector<int> perm(pool);
    for (int i = 0; i < pool; i++) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    btable.assign((size_t)ns * maxb, 0);
    int nxt = 0;
    for (int s = 0; s < ns; s++) {
        for (int j = 0; j < needed[s]; j++) btable[(size_t)s * maxb + j] = perm[nxt + j];
        nxt += needed[s];
        for (int j = needed[s]; j < maxb; j++) btable[(size_t)s * maxb + j] = perm[(nxt + j) % pool];
    }
    Kc.resize((size_t)pool * bs * Hkv * d);
    Vc.resize((size_t)pool * bs * Hkv * d);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& x : Kc) x = nd(rng);
    for (auto& x : Vc) x = nd(rng);
    if (fill9) {
        // garbage 9s in slots past each sequence's context (the statement's example)
        std::vector<char> inuse((size_t)pool * bs * Hkv, 0);
        for (int s = 0; s < ns; s++)
            for (int t = 0; t < clens[s]; t++) {
                int blk = btable[(size_t)s * maxb + t / bs];
                int slot = t % bs;
                for (int g = 0; g < Hkv; g++) inuse[((size_t)blk * bs + slot) * Hkv + g] = 1;
            }
        for (size_t i = 0; i < inuse.size(); i++)
            if (!inuse[i]) {
                for (int c = 0; c < d; c++) {
                    Kc[i * d + c] = 9.0f;
                    Vc[i * d + c] = 9.0f;
                }
            }
    }
    Q.assign((size_t)total_q * Hq * d, 0.0f);
    if (!zero_q) {
        for (int s = 0; s < ns; s++)
            for (int i = cuq[s]; i < cuq[s + 1]; i++)
                for (int h = 0; h < Hq; h++)
                    for (int c = 0; c < d; c++)
                        Q[((size_t)i * Hq + h) * d + c] = q_scale * nd(rng);
    }
}

static bool run_case(const std::vector<float>& Q, const std::vector<float>& Kc,
                     const std::vector<float>& Vc, const std::vector<int>& btable,
                     const std::vector<int>& ctxl, const std::vector<int>& cuq,
                     int ns, int total_q, int Hq, int Hkv, int d, int bs, int maxb,
                     const char* tag) {
    size_t qn = (size_t)total_q * Hq * d;
    size_t cn = (size_t)Kc.size();
    int* d_q = (int*)cuda_malloc_f(qn);
    int* d_k = (int*)cuda_malloc_f(cn);
    int* d_v = (int*)cuda_malloc_f(cn);
    int* d_bt = cuda_malloc_i(btable.size());
    int* d_cl = cuda_malloc_i(ctxl.size());
    int* d_cu = cuda_malloc_i(cuq.size());
    int* d_o = (int*)cuda_malloc_f(qn);
    std::vector<float> g(qn, 777.0f);
    cuda_memcpy_h2d(d_o, g.data(), qn * 4);
    cuda_memcpy_h2d(d_q, Q.data(), qn * 4);
    cuda_memcpy_h2d(d_k, Kc.data(), cn * 4);
    cuda_memcpy_h2d(d_v, Vc.data(), cn * 4);
    cuda_memcpy_h2d(d_bt, btable.data(), btable.size() * 4);
    cuda_memcpy_h2d(d_cl, ctxl.data(), ctxl.size() * 4);
    cuda_memcpy_h2d(d_cu, cuq.data(), cuq.size() * 4);
    solve((float*)d_q, (float*)d_k, (float*)d_v, (int*)d_bt, (int*)d_cl, (int*)d_cu,
          (float*)d_o, ns, total_q, Hq, Hkv, d, bs, maxb);
    cuda_sync();
    double scale = 1.0 / sqrt((double)d);
    std::vector<float> got(qn);
    cuda_memcpy_d2h(got.data(), d_o, qn * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    // sampled (token, head) pairs, full causal prefix each
    struct P { int i, h; };
    std::vector<P> checks;
    if (total_q * Hq <= 4096) {
        for (int i = 0; i < total_q; i++)
            for (int h = 0; h < Hq; h++) checks.push_back({i, h});
    } else {
        for (int k = 0; k < 256; k++) {
            int i = (int)((long long)k * total_q / 256);
            int h = k % Hq;
            checks.push_back({i, h});
        }
    }
    for (auto [i, h] : checks) {
        int seq = 0;
        while (seq + 1 < ns && cuq[seq + 1] <= i) seq++;
        int L = ctxl[seq], n = cuq[seq + 1] - cuq[seq];
        int p = L - n + (i - cuq[seq]);
        int gp = h / (Hq / Hkv);
        std::vector<double> sc(p + 1);
        double mx = -1e300;
        for (int t = 0; t <= p; t++) {
            int blk = btable[(size_t)seq * maxb + t / bs];
            int slot = t % bs;
            size_t off = ((size_t)blk * bs + slot) * (Hkv * d) + (size_t)gp * d;
            double acc = 0;
            for (int c = 0; c < d; c++)
                acc += (double)Q[((size_t)i * Hq + h) * d + c] * Kc[off + c];
            sc[t] = acc * scale;
            if (sc[t] > mx) mx = sc[t];
        }
        double Lacc = 0;
        for (int t = 0; t <= p; t++) { sc[t] = exp(sc[t] - mx); Lacc += sc[t]; }
        for (int c = 0; c < d; c++) {
            double acc = 0;
            for (int t = 0; t <= p; t++) {
                int blk = btable[(size_t)seq * maxb + t / bs];
                int slot = t % bs;
                size_t off = ((size_t)blk * bs + slot) * (Hkv * d) + (size_t)gp * d;
                acc += sc[t] * Vc[off + c];
            }
            float want = (float)(acc / Lacc);
            size_t idx = ((size_t)i * Hq + h) * d + c;
            float df = fabsf(got[idx] - want);
            if (df > 1e-3f + 1e-3f * fabsf(want)) {
                if (first == SIZE_MAX) first = idx;
                bad++; if (df > worst) worst = df;
            }
        }
    }
    bool ok = bad == 0;
    printf("%-12s ns=%d tq=%d Hq=%d Hkv=%d d=%d bs=%d (%zu checks): %s", tag, ns, total_q,
           Hq, Hkv, d, bs, checks.size(), ok ? "ok" : "FAIL");
    if (!ok) {
        size_t fi = (first == SIZE_MAX) ? 0 : first;
        printf(" (bad=%d first=[i%zu,h%zu,c%zu] got %g worst %g)", bad, fi / (Hq * d),
               (fi / d) % Hq, fi % d, first == SIZE_MAX ? 0.f : got[fi], worst);
    }
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(145);
    // statement example (hand-checked [1.5,1.5; 1.5,1.5] / [2,2; 1.6626,1.6626])
    {
        int ns = 1, total_q = 2, Hq = 2, Hkv = 1, d = 2, bs = 2, maxb = 2;
        std::vector<float> Q = {0,0, 2,0,  0,0, 2,0};
        // pool: 2+1 = 3 blocks; block_table = [[2, 0]]; K/V in blocks 2,0 as per statement
        std::vector<int> btable = {2, 0}, ctxl = {3}, cuq = {0, 2};
        // K rows (t=0,1 in block 2 slots 0,1; t=2 in block 0 slot 0):
        std::vector<float> Kc(3 * 2 * 1 * 2, 9.0f), Vc(3 * 2 * 1 * 2, 9.0f);
        // block 2: slots 0,1 = K rows (1,0),(1,0); block 0 slot 0 = (0,1)
        Kc[(2 * 2 + 0) * 2 + 0] = 1; Kc[(2 * 2 + 0) * 2 + 1] = 0;
        Kc[(2 * 2 + 1) * 2 + 0] = 1; Kc[(2 * 2 + 1) * 2 + 1] = 0;
        Kc[(0 * 2 + 0) * 2 + 0] = 0; Kc[(0 * 2 + 0) * 2 + 1] = 1;
        Vc[(2 * 2 + 0) * 2 + 0] = 3; Vc[(2 * 2 + 0) * 2 + 1] = 0;
        Vc[(2 * 2 + 1) * 2 + 0] = 0; Vc[(2 * 2 + 1) * 2 + 1] = 3;
        Vc[(0 * 2 + 0) * 2 + 0] = 3; Vc[(0 * 2 + 0) * 2 + 1] = 3;
        if (!run_case(Q, Kc, Vc, btable, ctxl, cuq, ns, total_q, Hq, Hkv, d, bs, maxb,
                      "example")) return 1;
    }
    // smallest: one decode token, one-token context, bs=1
    {
        std::vector<float> Q, Kc, Vc; std::vector<int> bt, cl, cu;
        gen_case(Q, Kc, Vc, bt, cl, cu, {1}, {1}, 1, 1, 4, 1, rng, 1.0f, false, false);
        if (!run_case(Q, Kc, Vc, bt, cl, cu, 1, 1, 1, 1, 4, 1, 1, "min")) return 1;
    }
    // fresh prompt (q_len == ctx): plain causal prefill
    {
        std::vector<float> Q, Kc, Vc; std::vector<int> bt, cl, cu;
        gen_case(Q, Kc, Vc, bt, cl, cu, {3}, {3}, 2, 2, 8, 4, rng, 1.0f, false, false);
        if (!run_case(Q, Kc, Vc, bt, cl, cu, 1, 3, 2, 2, 8, 4, 1, "fresh")) return 1;
    }
    // pure decode, GQA group 4, partial trailing blocks
    {
        std::vector<float> Q, Kc, Vc; std::vector<int> bt, cl, cu;
        gen_case(Q, Kc, Vc, bt, cl, cu, {1,1,1,1}, {1,5,17,33}, 8, 2, 16, 4, rng, 1.0f, false, false);
        if (!run_case(Q, Kc, Vc, bt, cl, cu, 4, 4, 8, 2, 16, 4, 9, "gqa-decode")) return 1;
    }
    // chunk after long prefix
    {
        std::vector<float> Q, Kc, Vc; std::vector<int> bt, cl, cu;
        gen_case(Q, Kc, Vc, bt, cl, cu, {4,7}, {64,100}, 4, 2, 32, 16, rng, 1.0f, false, false);
        if (!run_case(Q, Kc, Vc, bt, cl, cu, 2, 11, 4, 2, 32, 16, 7, "chunked")) return 1;
    }
    // zero queries with garbage 9s past context (padding slots must be ignored)
    {
        std::vector<float> Q, Kc, Vc; std::vector<int> bt, cl, cu;
        gen_case(Q, Kc, Vc, bt, cl, cu, {5,3}, {5,30}, 4, 1, 8, 8, rng, 1.0f, true, true);
        if (!run_case(Q, Kc, Vc, bt, cl, cu, 2, 8, 4, 1, 8, 8, 4, "zero-q-9s")) return 1;
    }
    // big scores (±100 via q_scale=20), MQA
    {
        std::vector<float> Q, Kc, Vc; std::vector<int> bt, cl, cu;
        gen_case(Q, Kc, Vc, bt, cl, cu, {16,1}, {48,255}, 8, 1, 64, 16, rng, 20.0f, false, true);
        if (!run_case(Q, Kc, Vc, bt, cl, cu, 2, 17, 8, 1, 64, 16, 16, "big-scores")) return 1;
    }
    // MHA non-pow2, bs=64
    {
        std::vector<float> Q, Kc, Vc; std::vector<int> bt, cl, cu;
        gen_case(Q, Kc, Vc, bt, cl, cu, {30,1,100}, {30,1000,255}, 4, 4, 64, 64, rng, 1.0f, false, true);
        if (!run_case(Q, Kc, Vc, bt, cl, cu, 3, 131, 4, 4, 64, 64, 16, "mha-64")) return 1;
    }
    // mixed vLLM-style batch
    {
        std::vector<float> Q, Kc, Vc; std::vector<int> bt, cl, cu;
        gen_case(Q, Kc, Vc, bt, cl, cu, {1,128,1,63,256,1}, {2048,128,511,777,1300,4096},
                 16, 4, 128, 16, rng, 1.0f, false, true);
        if (!run_case(Q, Kc, Vc, bt, cl, cu, 6, 450, 16, 4, 128, 16, 256, "mixed")) return 1;
    }
    // perf shape: 4 prefill chunks + 28 decodes
    {
        std::vector<int> qlens, clens;
        for (int s = 0; s < 4; s++) { qlens.push_back(512); }
        clens = {512, 1536, 2560, 4096};
        for (int s = 0; s < 28; s++) { qlens.push_back(1); clens.push_back(1024 + 128 * s); }
        std::vector<float> Q, Kc, Vc; std::vector<int> bt, cl, cu;
        gen_case(Q, Kc, Vc, bt, cl, cu, qlens, clens, 32, 8, 128, 16, rng, 1.0f, false, false);
        int total_q = 4 * 512 + 28;
        if (!run_case(Q, Kc, Vc, bt, cl, cu, 32, total_q, 32, 8, 128, 16, 256, "perf-shape")) return 1;
    }
    printf("paged-chunked-prefill-attention: all ok\n");
    return 0;
}
