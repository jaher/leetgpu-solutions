// Spec: Softcapped sliding-window attention with GQA (hard)
// LeetGPU challenge 152: s = cap·tanh(QK^T/(√d·cap)), window j ∈ [max(0,i-w+1), i],
// GQA g = h/(Hq/Hkv). Reference: CPU double. Tolerance 1e-5 + 1e-5 rel
// (platform atol/rtol; the cap bounds scores so fp32 error stays small).
// Perf: Hq=16, Hkv=4, S=4096, d=64, w=1024, cap=10.
// Signature: solve(Q, K, V, output, Hq, Hkv, S, d, w, cap)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <tuple>

extern "C" void solve(const float* Q, const float* K, const float* V, float* output,
                      int num_q_heads, int num_kv_heads, int seq_len, int head_dim, int window_size,
                      float softcap);

static bool run_case(const std::vector<float>& Q, const std::vector<float>& K,
                     const std::vector<float>& V, int Hq, int Hkv, int S, int d,
                     int w, float cap, bool full, const char* tag) {
    size_t qn = (size_t)Hq * S * d, kvn = (size_t)Hkv * S * d;
    int* d_q = (int*)cuda_malloc_f(qn);
    int* d_k = (int*)cuda_malloc_f(kvn);
    int* d_v = (int*)cuda_malloc_f(kvn);
    int* d_o = (int*)cuda_malloc_f(qn);
    std::vector<float> g(qn, 777.0f);
    cuda_memcpy_h2d(d_o, g.data(), qn * 4);
    cuda_memcpy_h2d(d_q, Q.data(), qn * 4);
    cuda_memcpy_h2d(d_k, K.data(), kvn * 4);
    cuda_memcpy_h2d(d_v, V.data(), kvn * 4);
    solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_o, Hq, Hkv, S, d, w, cap);
    cuda_sync();
    double scale = 1.0 / sqrt((double)d);
    std::vector<float> got(qn);
    cuda_memcpy_d2h(got.data(), d_o, qn * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    std::vector<int> heads;
    if (full) { for (int h = 0; h < Hq; h++) heads.push_back(h); }
    else { heads = {0, Hq / 2, Hq - 1}; }
    for (int h : heads) {
        int gp = h / (Hq / Hkv);
        for (int i = 0; i < S; i++) {
            int lo = std::max(0, i - w + 1);
            std::vector<double> sc(i - lo + 1);
            double mx = -1e300;
            for (int j = lo; j <= i; j++) {
                double acc = 0;
                for (int c = 0; c < d; c++)
                    acc += (double)Q[((size_t)h * S + i) * d + c] * K[((size_t)gp * S + j) * d + c];
                sc[j - lo] = (double)cap * tanh(acc * scale / (double)cap);
                if (sc[j - lo] > mx) mx = sc[j - lo];
            }
            double L = 0;
            for (size_t k = 0; k < sc.size(); k++) { sc[k] = exp(sc[k] - mx); L += sc[k]; }
            for (int c = 0; c < d; c++) {
                double acc = 0;
                for (int j = lo; j <= i; j++)
                    acc += sc[j - lo] * V[((size_t)gp * S + j) * d + c];
                float want = (float)(acc / L);
                size_t idx = ((size_t)h * S + i) * d + c;
                float df = fabsf(got[idx] - want);
                if (df > 1e-5f + 1e-5f * fabsf(want)) {
                    if (first == SIZE_MAX) first = idx;
                    bad++; if (df > worst) worst = df;
                }
            }
        }
    }
    bool ok = bad == 0;
    printf("%-12s Hq=%d Hkv=%d S=%d d=%d w=%d cap=%g (%zu heads): %s", tag, Hq, Hkv, S, d,
           w, cap, heads.size(), ok ? "ok" : "FAIL");
    if (!ok) {
        size_t fi = (first == SIZE_MAX) ? 0 : first;
        printf(" (bad=%d first=[h%zu,i%zu,c%zu] got %g worst %g)", bad, fi / (S * d),
               (fi / d) % S, fi % d, first == SIZE_MAX ? 0.f : got[fi], worst);
    }
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(152);
    auto gen = [&](int Hq, int Hkv, int S, int d, float qkr, float vr) {
        std::uniform_real_distribution<float> uq(-qkr, qkr), uv(-vr, vr);
        std::vector<float> Q((size_t)Hq * S * d), K((size_t)Hkv * S * d), V((size_t)Hkv * S * d);
        for (auto& x : Q) x = uq(rng);
        for (auto& x : K) x = uq(rng);
        for (auto& x : V) x = uv(rng);
        return std::make_tuple(Q, K, V);
    };
    // statement example (hand-checked 12 values, cap=1, w=2)
    {
        int Hq = 2, Hkv = 1, S = 3, d = 2, w = 2;
        float cap = 1.0f;
        std::vector<float> Q = {2,0, 0,2, 2,2,  -2,0, 0,-2, 2,-2};
        std::vector<float> K = {1,0, 0,1, 1,-1};
        std::vector<float> V = {1,2, 3,4, 5,6};
        if (!run_case(Q, K, V, Hq, Hkv, S, d, w, cap, true, "example")) return 1;
    }
    // single token, two heads sharing one KV head, w=1: output = V row
    {
        int Hq = 2, Hkv = 1, S = 1, d = 4, w = 1;
        std::vector<float> Q = {1,-2,0.5f,3,  -1,0,2,-0.5f};
        std::vector<float> K = {0.5f,1,-1,2};
        std::vector<float> V = {3,-2,1,0.5f};
        if (!run_case(Q, K, V, Hq, Hkv, S, d, w, 5.0f, true, "single")) return 1;
    }
    // window = 1: output = V[h/2, i] exactly (inclusive-window trap)
    {
        auto [Q, K, V] = gen(4, 2, 5, 8, 2.0f, 1.0f);
        if (!run_case(Q, K, V, 4, 2, 5, 8, 1, 10.0f, true, "w1")) return 1;
    }
    // window = 3 (off-by-one trap), cap=30
    {
        auto [Q, K, V] = gen(2, 1, 9, 4, 2.0f, 1.0f);
        if (!run_case(Q, K, V, 2, 1, 9, 4, 3, 30.0f, true, "w3")) return 1;
    }
    // window = 4, cap=50 (cap ceiling)
    {
        auto [Q, K, V] = gen(2, 2, 12, 8, 2.0f, 1.0f);
        if (!run_case(Q, K, V, 2, 2, 12, 8, 4, 50.0f, true, "w4-cap50")) return 1;
    }
    // window ≥ seq_len: plain causal softcapped
    {
        auto [Q, K, V] = gen(2, 2, 32, 16, 2.0f, 1.0f);
        if (!run_case(Q, K, V, 2, 2, 32, 16, 100, 20.0f, true, "full-window")) return 1;
    }
    // small cap (2) with big scores (±30 pre-cap) — saturation path
    {
        auto [Q, K, V] = gen(2, 1, 64, 32, 4.0f, 1.0f);
        if (!run_case(Q, K, V, 2, 1, 64, 32, 20, 2.0f, true, "small-cap")) return 1;
    }
    // GQA mapping trap (8 query heads, 2 KV heads)
    {
        auto [Q, K, V] = gen(8, 2, 64, 16, 2.0f, 1.0f);
        if (!run_case(Q, K, V, 8, 2, 64, 16, 16, 10.0f, true, "gqa")) return 1;
    }
    // multi-head non-pow2 (S=255, w=37)
    {
        auto [Q, K, V] = gen(4, 4, 255, 32, 2.0f, 1.0f);
        if (!run_case(Q, K, V, 4, 4, 255, 32, 37, 15.0f, false, "np2")) return 1;
    }
    // multi-query one KV head (tile tails in sequence and window)
    {
        auto [Q, K, V] = gen(4, 1, 333, 64, 2.0f, 1.0f);
        if (!run_case(Q, K, V, 4, 1, 333, 64, 100, 10.0f, false, "mq")) return 1;
    }
    // perf shape Hq=16, Hkv=4, S=4096, d=64, w=1024, cap=10
    {
        auto [Q, K, V] = gen(16, 4, 4096, 64, 2.0f, 1.0f);
        if (!run_case(Q, K, V, 16, 4, 4096, 64, 1024, 10.0f, false, "perf-shape")) return 1;
    }
    printf("softcapped-sliding-window-attention: all ok\n");
    return 0;
}
