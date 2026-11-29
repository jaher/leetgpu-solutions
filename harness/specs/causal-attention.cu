// Spec: Causal self-attention (hard)
// LeetGPU challenge 53: single-head causal SDPA, mask j > i -> -inf.
// Reference: CPU double. Tolerance 2e-3 + 2e-3 rel (fp32 flash chain).
// Perf: M=5000.
// Signature: solve(Q, K, V, output, M, d)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* Q, const float* K, const float* V,
                      float* output, int M, int d);

static bool run_case(const std::vector<float>& Q, const std::vector<float>& K,
                     const std::vector<float>& V, int M, int d, const char* tag) {
    size_t n = (size_t)M * d;
    int* d_q = (int*)cuda_malloc_f(n);
    int* d_k = (int*)cuda_malloc_f(n);
    int* d_v = (int*)cuda_malloc_f(n);
    int* d_o = (int*)cuda_malloc_f(n);
    std::vector<float> g(n, 777.0f);
    cuda_memcpy_h2d(d_o, g.data(), n * 4);
    cuda_memcpy_h2d(d_q, Q.data(), n * 4);
    cuda_memcpy_h2d(d_k, K.data(), n * 4);
    cuda_memcpy_h2d(d_v, V.data(), n * 4);
    solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_o, M, d);
    cuda_sync();
    double scale = 1.0 / sqrt((double)d);
    std::vector<float> ref(n);
    for (int m = 0; m < M; m++) {
        // causal softmax over keys 0..m
        std::vector<double> sc(m + 1);
        double mx = -1e30;
        for (int j = 0; j <= m; j++) {
            double acc = 0;
            for (int c = 0; c < d; c++)
                acc += (double)Q[(size_t)m * d + c] * K[(size_t)j * d + c];
            sc[j] = acc * scale;
            if (sc[j] > mx) mx = sc[j];
        }
        double L = 0;
        for (int j = 0; j <= m; j++) { sc[j] = exp(sc[j] - mx); L += sc[j]; }
        for (int c = 0; c < d; c++) {
            double acc = 0;
            for (int j = 0; j <= m; j++)
                acc += sc[j] * V[(size_t)j * d + c];
            ref[(size_t)m * d + c] = (float)(acc / L);
        }
    }
    std::vector<float> got(n);
    cuda_memcpy_d2h(got.data(), d_o, n * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 2e-3f + 2e-3f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s M=%d d=%d: %s", tag, M, d, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0 : got[first],
                    first == SIZE_MAX ? 0 : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(53);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // statement example 1: identity Q/K
    {
        std::vector<float> Q = {1,0,0,0, 0,1,0,0};
        std::vector<float> K = {1,0,0,0, 0,1,0,0};
        std::vector<float> V = {1,2,3,4, 5,6,7,8};
        if (!run_case(Q, K, V, 2, 4, "example1")) return 1;
    }
    // statement example 2
    {
        std::vector<float> Q = {0,0, 1,1};
        std::vector<float> K = {1,0, 0,1};
        std::vector<float> V = {3,4, 5,6};
        if (!run_case(Q, K, V, 2, 2, "example2")) return 1;
    }
    // M=1: causal = softmax over the single key
    {
        int M = 1, d = 8;
        std::vector<float> Q(M*d), K(M*d), V(M*d);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        if (!run_case(Q, K, V, M, d, "single-row")) return 1;
    }
    // partial blocks: M = 1..5 (the #26 partial-block trigger)
    for (int M = 2; M <= 5; M++) {
        int d = 16;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        char tag[16];
        snprintf(tag, sizeof tag, "M%d", M);
        if (!run_case(Q, K, V, M, d, tag)) return 1;
    }
    // d=128 max
    {
        int M = 16, d = 128;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        if (!run_case(Q, K, V, M, d, "d128")) return 1;
    }
    // moderate: M=256, d=64
    {
        int M = 256, d = 64;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        if (!run_case(Q, K, V, M, d, "moderate")) return 1;
    }
    // perf shape M=5000, d=128 — sampled rows (CPU ref O(M^2 d) too slow in full)
    {
        int M = 5000, d = 128;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        size_t n = (size_t)M * d;
        int* d_q = (int*)cuda_malloc_f(n);
        int* d_k = (int*)cuda_malloc_f(n);
        int* d_v = (int*)cuda_malloc_f(n);
        int* d_o = (int*)cuda_malloc_f(n);
        cuda_memcpy_h2d(d_q, Q.data(), n * 4);
        cuda_memcpy_h2d(d_k, K.data(), n * 4);
        cuda_memcpy_h2d(d_v, V.data(), n * 4);
        solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_o, M, d);
        cuda_sync();
        std::vector<float> got(n);
        cuda_memcpy_d2h(got.data(), d_o, n * 4);
        int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
        // sample 12 rows across the range (early, middle, late — the causal
        // triangle's geometry changes along M)
        int rows[12] = {0, 1, 7, 31, 63, 100, 500, 1000, 2000, 3000, 4000, 4999};
        for (int ri = 0; ri < 12; ri++) {
            int m = rows[ri];
            std::vector<double> sc(m + 1);
            double mx = -1e30;
            for (int j = 0; j <= m; j++) {
                double acc = 0;
                for (int c = 0; c < d; c++)
                    acc += (double)Q[(size_t)m * d + c] * K[(size_t)j * d + c];
                sc[j] = acc * (1.0 / sqrt((double)d));
                if (sc[j] > mx) mx = sc[j];
            }
            double L = 0;
            for (int j = 0; j <= m; j++) { sc[j] = exp(sc[j] - mx); L += sc[j]; }
            for (int c = 0; c < d; c++) {
                double acc = 0;
                for (int j = 0; j <= m; j++)
                    acc += sc[j] * V[(size_t)j * d + c];
                float want = (float)(acc / L);
                float df = fabsf(got[(size_t)m * d + c] - want);
                if (df > 2e-3f + 2e-3f * fabsf(want)) {
                    if (first == SIZE_MAX) first = (size_t)m * d + c;
                    bad++; if (df > worst) worst = df;
                }
            }
        }
        bool ok = bad == 0;
        printf("%-12s M=%d d=%d (12 rows): %s", "perf-shape", M, d, ok ? "ok" : "FAIL");
        if (!ok) printf(" (bad=%d first=[%zu] worst %g)", bad, first, worst);
        printf("\n");
        cuda_free_all();
        if (!ok) return 1;
    }
    printf("causal-attention: all ok\n");
    return 0;
}
