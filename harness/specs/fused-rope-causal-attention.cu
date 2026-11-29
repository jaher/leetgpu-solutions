// Spec: Fused RoPE causal attention with GQA (hard)
// LeetGPU challenge 153: rotate-half RoPE fused into causal GQA attention.
// cos/sin (S, d/2); q row i rotated with row i, k row j with row j; V not
// rotated; inputs must not be modified. Reference: CPU double.
// Tolerance 1e-5 + 1e-5 rel (platform atol/rtol).
// Perf: Hq=16, Hkv=4, S=4096, d=64.
// Signature: solve(Q, K, V, cos, sin, output, Hq, Hkv, S, d)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <tuple>

extern "C" void solve(const float* Q, const float* K, const float* V, const float* cos,
                      const float* sin, float* output, int num_q_heads, int num_kv_heads,
                      int seq_len, int head_dim);

// standard RoPE tables (float64 angles rounded to float32, like the platform)
static void make_tables(std::vector<float>& cos, std::vector<float>& sin, int S, int d,
                        double base = 10000.0) {
    int half = d / 2;
    cos.resize((size_t)S * half);
    sin.resize((size_t)S * half);
    for (int p = 0; p < S; p++)
        for (int j = 0; j < half; j++) {
            double theta = (double)p * std::pow(base, -2.0 * j / d);
            cos[(size_t)p * half + j] = (float)std::cos(theta);
            sin[(size_t)p * half + j] = (float)std::sin(theta);
        }
}

static bool run_case(const std::vector<float>& Q, const std::vector<float>& K,
                     const std::vector<float>& V, const std::vector<float>& cost,
                     const std::vector<float>& sint, int Hq, int Hkv, int S, int d,
                     bool full, const char* tag) {
    size_t qn = (size_t)Hq * S * d, kvn = (size_t)Hkv * S * d;
    int* d_q = (int*)cuda_malloc_f(qn);
    int* d_k = (int*)cuda_malloc_f(kvn);
    int* d_v = (int*)cuda_malloc_f(kvn);
    int* d_c = (int*)cuda_malloc_f(cost.size());
    int* d_s = (int*)cuda_malloc_f(sint.size());
    int* d_o = (int*)cuda_malloc_f(qn);
    // pre-fill output with 123 and ALSO pre-fill a copy of the inputs to verify
    // they are unmodified
    std::vector<float> g(qn, 123.0f);
    cuda_memcpy_h2d(d_o, g.data(), qn * 4);
    cuda_memcpy_h2d(d_q, Q.data(), qn * 4);
    cuda_memcpy_h2d(d_k, K.data(), kvn * 4);
    cuda_memcpy_h2d(d_v, V.data(), kvn * 4);
    cuda_memcpy_h2d(d_c, cost.data(), cost.size() * 4);
    cuda_memcpy_h2d(d_s, sint.data(), sint.size() * 4);
    solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_c, (float*)d_s, (float*)d_o,
          Hq, Hkv, S, d);
    cuda_sync();
    double scale = 1.0 / sqrt((double)d);
    int half = d / 2;
    // double reference with the rotate-half convention
    auto rope_dot = [&](const std::vector<float>& X, size_t xo, const std::vector<float>& Y,
                        size_t yo, int px, int py) {
        double acc = 0;
        for (int j = 0; j < half; j++) {
            double cx = cost[(size_t)px * half + j], sx = sint[(size_t)px * half + j];
            double cy = cost[(size_t)py * half + j], sy = sint[(size_t)py * half + j];
            double xr0 = X[xo + j] * cx - X[xo + j + half] * sx;
            double xr1 = X[xo + j + half] * cx + X[xo + j] * sx;
            double yr0 = Y[yo + j] * cy - Y[yo + j + half] * sy;
            double yr1 = Y[yo + j + half] * cy + Y[yo + j] * sy;
            acc += xr0 * yr0 + xr1 * yr1;
        }
        return acc;
    };
    // verify inputs unmodified (download and compare)
    std::vector<float> qb(qn), kb(kvn);
    cuda_memcpy_d2h(qb.data(), d_q, qn * 4);
    cuda_memcpy_d2h(kb.data(), d_k, kvn * 4);
    int mut = 0;
    for (size_t i = 0; i < qn; i++) if (qb[i] != Q[i]) mut++;
    for (size_t i = 0; i < kvn; i++) if (kb[i] != K[i]) mut++;
    std::vector<float> got(qn);
    cuda_memcpy_d2h(got.data(), d_o, qn * 4);
    int bad = mut; size_t first = SIZE_MAX; float worst = 0.0f;
    if (mut && first == SIZE_MAX) first = 0;
    std::vector<int> heads;
    if (full || Hq <= 8) { for (int h = 0; h < Hq; h++) heads.push_back(h); }
    else { heads = {0, Hq / 2, Hq - 1}; }
    for (int h : heads) {
        int gp = h / (Hq / Hkv);
        for (int i = 0; i < S; i++) {
            std::vector<double> sc(i + 1);
            double mx = -1e300;
            for (int j = 0; j <= i; j++) {
                double s = rope_dot(Q, ((size_t)h * S + i) * d, K, ((size_t)gp * S + j) * d, i, j) * scale;
                sc[j] = s;
                if (s > mx) mx = s;
            }
            double L = 0;
            for (int j = 0; j <= i; j++) { sc[j] = exp(sc[j] - mx); L += sc[j]; }
            for (int c = 0; c < d; c++) {
                double acc = 0;
                for (int j = 0; j <= i; j++)
                    acc += sc[j] * V[((size_t)gp * S + j) * d + c];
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
    printf("%-12s Hq=%d Hkv=%d S=%d d=%d (%zu heads): %s", tag, Hq, Hkv, S, d, heads.size(),
           ok ? "ok" : "FAIL");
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
    std::mt19937 rng(153);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> u2(-2.0f, 2.0f), u1(-1.0f, 1.0f);
    auto gen = [&](int Hq, int Hkv, int S, int d, float qkr) {
        std::vector<float> Q((size_t)Hq * S * d), K((size_t)Hkv * S * d), V((size_t)Hkv * S * d);
        std::uniform_real_distribution<float> uq(-qkr, qkr);
        for (auto& x : Q) x = uq(rng);
        for (auto& x : K) x = uq(rng);
        for (auto& x : V) x = u1(rng);
        return std::make_tuple(Q, K, V);
    };
    // statement example (hand-checked output matrix; 90° per position on pair 0)
    {
        int Hq = 1, Hkv = 1, S = 3, d = 4;
        std::vector<float> Q = {1,0,0,1, 1,0,0,1, 1,0,0,1};
        std::vector<float> K = Q, V = {1,0,0,0, 0,1,0,0, 0,0,1,0};
        std::vector<float> cost = {1,1, 0,1, -1,1};
        std::vector<float> sint = {0,0, 1,0, 0,0};
        if (!run_case(Q, K, V, cost, sint, Hq, Hkv, S, d, true, "example")) return 1;
    }
    // single token: output = V row whatever the rotation
    {
        std::vector<float> Q = {1,-2,0.5f,3, -1,0,2,-0.5f};
        std::vector<float> K = {0.5f,1,-1,2};
        std::vector<float> V = {3,-2,1,0.5f};
        std::vector<float> cost, sint;
        make_tables(cost, sint, 1, 4);
        if (!run_case(Q, K, V, cost, sint, 2, 1, 1, 4, true, "single")) return 1;
    }
    // 7 tokens, non-pow2
    {
        auto [Q, K, V] = gen(1, 1, 7, 4, 2.0f);
        std::vector<float> cost, sint;
        make_tables(cost, sint, 7, 4);
        if (!run_case(Q, K, V, cost, sint, 1, 1, 7, 4, true, "s7")) return 1;
    }
    // GQA 2/2, S=32, d=16, negative cos/sin mix
    {
        auto [Q, K, V] = gen(2, 2, 32, 16, 2.0f);
        std::vector<float> cost, sint;
        make_tables(cost, sint, 32, 16);
        if (!run_case(Q, K, V, cost, sint, 2, 2, 32, 16, true, "gqa22")) return 1;
    }
    // arbitrary angles (not a geometric base) — catches factoring shortcuts
    {
        int Hq = 2, Hkv = 1, S = 64, d = 32;
        std::vector<float> Q((size_t)Hq * S * d), K((size_t)Hkv * S * d), V((size_t)Hkv * S * d);
        for (auto& x : Q) x = 3.0f * u2(rng);
        for (auto& x : K) x = 3.0f * u2(rng);
        for (auto& x : V) x = u1(rng);
        std::uniform_real_distribution<float> ua(-(float)M_PI, (float)M_PI);
        std::vector<float> ang((size_t)S * (d / 2));
        for (auto& x : ang) x = ua(rng);
        std::vector<float> cost((size_t)S * (d / 2)), sint((size_t)S * (d / 2));
        for (size_t i = 0; i < ang.size(); i++) { cost[i] = cosf(ang[i]); sint[i] = sinf(ang[i]); }
        if (!run_case(Q, K, V, cost, sint, Hq, Hkv, S, d, true, "arb-ang")) return 1;
    }
    // GQA 8/2 (mapping trap)
    {
        auto [Q, K, V] = gen(8, 2, 64, 16, 2.0f);
        std::vector<float> cost, sint;
        make_tables(cost, sint, 64, 16);
        if (!run_case(Q, K, V, cost, sint, 8, 2, 64, 16, true, "gqa82")) return 1;
    }
    // MHA non-pow2: S=255, d=34 (even, non-bucket → default <128>)
    {
        auto [Q, K, V] = gen(4, 4, 255, 34, 2.0f);
        std::vector<float> cost, sint;
        make_tables(cost, sint, 255, 34);
        if (!run_case(Q, K, V, cost, sint, 4, 4, 255, 34, false, "d34")) return 1;
    }
    // multi-query, S=1000, d=128, base 500000 (Llama 3 style)
    {
        auto [Q, K, V] = gen(8, 1, 1000, 128, 1.0f);
        std::vector<float> cost, sint;
        make_tables(cost, sint, 1000, 128, 500000.0);
        if (!run_case(Q, K, V, cost, sint, 8, 1, 1000, 128, false, "base500k")) return 1;
    }
    // realistic 2048
    {
        auto [Q, K, V] = gen(16, 4, 2048, 64, 1.0f);
        std::vector<float> cost, sint;
        make_tables(cost, sint, 2048, 64);
        if (!run_case(Q, K, V, cost, sint, 16, 4, 2048, 64, false, "s2048")) return 1;
    }
    // perf shape Hq=16, Hkv=4, S=4096, d=64
    {
        auto [Q, K, V] = gen(16, 4, 4096, 64, 1.0f);
        std::vector<float> cost, sint;
        make_tables(cost, sint, 4096, 64);
        if (!run_case(Q, K, V, cost, sint, 16, 4, 4096, 64, false, "perf-shape")) return 1;
    }
    printf("fused-rope-causal-attention: all ok\n");
    return 0;
}
