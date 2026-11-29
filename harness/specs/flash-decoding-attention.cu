// Spec: Flash decoding attention (hard)
// LeetGPU challenge 141: T decode queries × S-long KV cache, full softmax
// attention (no causal mask). Split-KV flash decoding expected but any correct
// kernel passes. Reference: CPU double (matches platform's float64 reference);
// T·S·D ≤ 16·131072·256 too big for full — sample (t, h) heads fully over S.
// Tolerance 1e-4 + 1e-4 rel (platform atol/rtol).
// Perf: T=1, S=65536, H=32, D=128.
// Signature: solve(Q, K, V, output, T, S, H, D)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <tuple>

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int T, int S,
                      int H, int D);

static bool run_case(const std::vector<float>& Q, const std::vector<float>& K,
                     const std::vector<float>& V, int T, int S, int H, int D,
                     bool full, const char* tag) {
    size_t qn = (size_t)T * H * D, kn = (size_t)S * H * D, on = (size_t)T * H * D;
    int* d_q = (int*)cuda_malloc_f(qn);
    int* d_k = (int*)cuda_malloc_f(kn);
    int* d_v = (int*)cuda_malloc_f(kn);
    int* d_o = (int*)cuda_malloc_f(on);
    std::vector<float> g(on, 777.0f);
    cuda_memcpy_h2d(d_o, g.data(), on * 4);
    cuda_memcpy_h2d(d_q, Q.data(), qn * 4);
    cuda_memcpy_h2d(d_k, K.data(), kn * 4);
    cuda_memcpy_h2d(d_v, V.data(), kn * 4);
    solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_o, T, S, H, D);
    cuda_sync();
    double scale = 1.0 / sqrt((double)D);
    std::vector<float> got(on);
    cuda_memcpy_d2h(got.data(), d_o, on * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    std::vector<int> ths;                       // (t, h) pairs to check fully
    if (full) {
        for (int t = 0; t < T; t++)
            for (int h = 0; h < H; h++) ths.push_back(t * H + h);
    } else {
        ths = {0, (T * H) / 2, T * H - 1};
    }
    for (int th : ths) {
        int t = th / H, h = th % H;
        std::vector<double> sc(S);
        double mx = -1e300;
        for (int s = 0; s < S; s++) {
            double acc = 0;
            const float* q = Q.data() + ((size_t)t * H + h) * D;
            const float* kr = K.data() + ((size_t)s * H + h) * D;
            for (int c = 0; c < D; c++) acc += (double)q[c] * kr[c];
            sc[s] = acc * scale;
            if (sc[s] > mx) mx = sc[s];
        }
        double L = 0;
        for (int s = 0; s < S; s++) { sc[s] = exp(sc[s] - mx); L += sc[s]; }
        for (int c = 0; c < D; c++) {
            double acc = 0;
            for (int s = 0; s < S; s++)
                acc += sc[s] * V[((size_t)s * H + h) * D + c];
            float want = (float)(acc / L);
            size_t idx = (size_t)th * D + c;
            float df = fabsf(got[idx] - want);
            if (df > 1e-4f + 1e-4f * fabsf(want)) {
                if (first == SIZE_MAX) first = idx;
                bad++; if (df > worst) worst = df;
            }
        }
    }
    bool ok = bad == 0;
    printf("%-12s T=%d S=%d H=%d D=%d (%zu th): %s", tag, T, S, H, D, ths.size(),
           ok ? "ok" : "FAIL");
    if (!ok) {
        size_t fi = (first == SIZE_MAX) ? 0 : first;
        printf(" (bad=%d first=[th%zu,c%zu] got %g worst %g)", bad, fi / D, fi % D,
               first == SIZE_MAX ? 0.f : got[fi], worst);
    }
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(141);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    auto gen = [&](int T, int S, int H, int D, float sc, bool zero_q) {
        std::vector<float> Q((size_t)T * H * D), K((size_t)S * H * D), V((size_t)S * H * D);
        if (!zero_q) for (auto& x : Q) x = sc * ud(rng);
        for (auto& x : K) x = sc * ud(rng);
        for (auto& x : V) x = sc * ud(rng);
        return std::make_tuple(Q, K, V);
    };
    // statement example (hand-checked [3,4; 3.4067,4.4067])
    {
        int T = 2, S = 3, H = 1, D = 2;
        std::vector<float> Q = {1,0, 0,1};
        std::vector<float> K = {1,0, 0,1, 1,1};
        std::vector<float> V = {1,2, 3,4, 5,6};
        int* d_q = (int*)cuda_malloc_f(4); int* d_k = (int*)cuda_malloc_f(6);
        int* d_v = (int*)cuda_malloc_f(6); int* d_o = (int*)cuda_malloc_f(4);
        std::vector<float> g(4, 777.0f);
        cuda_memcpy_h2d(d_o, g.data(), 16);
        cuda_memcpy_h2d(d_q, Q.data(), 16); cuda_memcpy_h2d(d_k, K.data(), 24);
        cuda_memcpy_h2d(d_v, V.data(), 24);
        solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_o, T, S, H, D);
        cuda_sync();
        std::vector<float> got(4);
        cuda_memcpy_d2h(got.data(), d_o, 16);
        float want[4] = {3.0f, 4.0f, 3.4067f, 4.4067f};
        bool ok = true;
        for (int i = 0; i < 4; i++)
            if (fabsf(got[i] - want[i]) > 1e-3f) {
                printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false;
            }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // single query, single key: output = V
    {
        auto [Q, K, V] = gen(1, 1, 1, 1, 1.0f, false);
        if (!run_case(Q, K, V, 1, 1, 1, 1, true, "1x1")) return 1;
    }
    // zero queries → uniform attention
    {
        auto [Q, K, V] = gen(2, 4, 2, 4, 1.0f, true);
        if (!run_case(Q, K, V, 2, 4, 2, 4, true, "zero-q")) return 1;
    }
    // negative-only V
    {
        auto [Q, K, V] = gen(2, 8, 2, 8, 1.0f, false);
        for (auto& x : V) x = -fabsf(x);
        if (!run_case(Q, K, V, 2, 8, 2, 8, true, "neg-v")) return 1;
    }
    // large scores (softmax overflow trap)
    {
        auto [Q, K, V] = gen(4, 16, 2, 16, 6.0f, false);
        if (!run_case(Q, K, V, 4, 16, 2, 16, true, "big-scores")) return 1;
    }
    // non-pow2
    {
        auto [Q, K, V] = gen(3, 100, 3, 24, 1.0f, false);
        if (!run_case(Q, K, V, 3, 100, 3, 24, true, "np")) return 1;
    }
    // medium caches
    {
        auto [Q, K, V] = gen(1, 1024, 8, 64, 1.0f, false);
        if (!run_case(Q, K, V, 1, 1024, 8, 64, false, "1k")) return 1;
    }
    {
        auto [Q, K, V] = gen(4, 2048, 4, 128, 1.0f, false);
        if (!run_case(Q, K, V, 4, 2048, 4, 128, false, "2k")) return 1;
    }
    // 8K multi-query
    {
        auto [Q, K, V] = gen(1, 8192, 16, 128, 1.0f, false);
        if (!run_case(Q, K, V, 1, 8192, 16, 128, false, "8k")) return 1;
    }
    // perf shape T=1, S=65536, H=32, D=128 — sampled (t,h)
    {
        auto [Q, K, V] = gen(1, 65536, 32, 128, 1.0f, false);
        if (!run_case(Q, K, V, 1, 65536, 32, 128, false, "perf-shape")) return 1;
    }
    printf("flash-decoding-attention: all ok\n");
    return 0;
}
