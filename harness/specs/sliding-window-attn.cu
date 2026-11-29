// Spec: Sliding window attention (hard)
// LeetGPU challenge 59: single-head SDPA restricted to keys [i-w, i+w] clamped,
// w <= 32, d <= 128, inputs [-100, 100]. Reference: CPU double.
// Tolerance 2e-3 + 2e-3 rel.
// Perf: M=5000 (values [-1,1]).
// Signature: solve(Q, K, V, output, M, d, window_size)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* Q, const float* K, const float* V,
                      float* output, int M, int d, int window_size);

static bool run_case(const std::vector<float>& Q, const std::vector<float>& K,
                     const std::vector<float>& V, int M, int d, int w,
                     const char* tag) {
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
    solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_o, M, d, w);
    cuda_sync();
    double scale = 1.0 / sqrt((double)d);
    std::vector<float> ref(n);
    for (int m = 0; m < M; m++) {
        int lo = std::max(0, m - w), hi = std::min(M - 1, m + w);
        int nk = hi - lo + 1;
        std::vector<double> sc(nk);
        double mx = -1e30;
        for (int j = 0; j < nk; j++) {
            double acc = 0;
            for (int c = 0; c < d; c++)
                acc += (double)Q[(size_t)m * d + c] * K[(size_t)(lo + j) * d + c];
            sc[j] = acc * scale;
            if (sc[j] > mx) mx = sc[j];
        }
        double L = 0;
        for (int j = 0; j < nk; j++) { sc[j] = exp(sc[j] - mx); L += sc[j]; }
        for (int c = 0; c < d; c++) {
            double acc = 0;
            for (int j = 0; j < nk; j++)
                acc += sc[j] * V[(size_t)(lo + j) * d + c];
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
    printf("%-12s M=%d d=%d w=%d: %s", tag, M, d, w, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0 : got[first],
                    first == SIZE_MAX ? 0 : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(59);
    std::uniform_real_distribution<float> ud(-100.0f, 100.0f);
    std::uniform_real_distribution<float> ud1(-1.0f, 1.0f);

    // statement example 1 (w=1, M=2: both rows see both keys? M=2, w=1: row0 keys {0,1},
    // row1 keys {0,1})
    {
        std::vector<float> Q = {1,0,0,0, 0,1,0,0};
        std::vector<float> K = {1,0,0,0, 0,1,0,0};
        std::vector<float> V = {1,2,3,4, 5,6,7,8};
        if (!run_case(Q, K, V, 2, 4, 1, "example1")) return 1;
    }
    // statement example 2
    {
        std::vector<float> Q = {0,0,0, 0,1,0};
        std::vector<float> K = {1,0,0, 0,1,0};
        std::vector<float> V = {1,2,3, 5,6,7};
        if (!run_case(Q, K, V, 2, 3, 1, "example2")) return 1;
    }
    // M=1 (window clamps to the single key)
    {
        int M = 1, d = 8;
        std::vector<float> Q(M*d), K(M*d), V(M*d);
        for (auto& v : Q) v = ud(rng);
        for (auto& v : K) v = ud(rng);
        for (auto& v : V) v = ud(rng);
        if (!run_case(Q, K, V, M, d, 4, "single-row")) return 1;
    }
    // window larger than M (clamp both sides)
    {
        int M = 4, d = 8;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = ud(rng);
        for (auto& v : K) v = ud(rng);
        for (auto& v : V) v = ud(rng);
        if (!run_case(Q, K, V, M, d, 32, "w-gt-M")) return 1;
    }
    // max window at edges (row 0 and row M-1 have asymmetric clamped windows)
    {
        int M = 100, d = 16;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = ud(rng);
        for (auto& v : K) v = ud(rng);
        for (auto& v : V) v = ud(rng);
        if (!run_case(Q, K, V, M, d, 32, "w32-edges")) return 1;
    }
    // odd d
    {
        int M = 16, d = 7;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = ud(rng);
        for (auto& v : K) v = ud(rng);
        for (auto& v : V) v = ud(rng);
        if (!run_case(Q, K, V, M, d, 3, "odd-d")) return 1;
    }
    // d=128 max
    {
        int M = 16, d = 128;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = ud(rng);
        for (auto& v : K) v = ud(rng);
        for (auto& v : V) v = ud(rng);
        if (!run_case(Q, K, V, M, d, 32, "d128")) return 1;
    }
    // moderate ([-1,1] inputs — the ±100 range at d=64 makes the fp32 score
    // dot diverge from ANY double reference at cancellation cells; the
    // platform precision class governs, as in #84/#53)
    {
        int M = 512, d = 64;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = ud1(rng);
        for (auto& v : K) v = ud1(rng);
        for (auto& v : V) v = ud1(rng);
        if (!run_case(Q, K, V, M, d, 16, "moderate")) return 1;
    }
    // perf shape M=5000, d=128, values [-1,1] — sampled rows
    {
        int M = 5000, d = 128, w = 32;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = ud1(rng);
        for (auto& v : K) v = ud1(rng);
        for (auto& v : V) v = ud1(rng);
        size_t n = (size_t)M * d;
        int* d_q = (int*)cuda_malloc_f(n);
        int* d_k = (int*)cuda_malloc_f(n);
        int* d_v = (int*)cuda_malloc_f(n);
        int* d_o = (int*)cuda_malloc_f(n);
        cuda_memcpy_h2d(d_q, Q.data(), n * 4);
        cuda_memcpy_h2d(d_k, K.data(), n * 4);
        cuda_memcpy_h2d(d_v, V.data(), n * 4);
        solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_o, M, d, w);
        cuda_sync();
        std::vector<float> got(n);
        cuda_memcpy_d2h(got.data(), d_o, n * 4);
        int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
        int rows[10] = {0, 1, 31, 32, 33, 100, 1000, 2500, 4998, 4999};
        for (int ri = 0; ri < 10; ri++) {
            int m = rows[ri];
            int lo = std::max(0, m - w), hi = std::min(M - 1, m + w);
            int nk = hi - lo + 1;
            std::vector<double> sc(nk);
            double mx = -1e30;
            for (int j = 0; j < nk; j++) {
                double acc = 0;
                for (int c = 0; c < d; c++)
                    acc += (double)Q[(size_t)m * d + c] * K[(size_t)(lo + j) * d + c];
                sc[j] = acc * (1.0 / sqrt((double)d));
                if (sc[j] > mx) mx = sc[j];
            }
            double L = 0;
            for (int j = 0; j < nk; j++) { sc[j] = exp(sc[j] - mx); L += sc[j]; }
            for (int c = 0; c < d; c++) {
                double acc = 0;
                for (int j = 0; j < nk; j++)
                    acc += sc[j] * V[(size_t)(lo + j) * d + c];
                float want = (float)(acc / L);
                float df = fabsf(got[(size_t)m * d + c] - want);
                if (df > 2e-3f + 2e-3f * fabsf(want)) {
                    if (first == SIZE_MAX) first = (size_t)m * d + c;
                    bad++; if (df > worst) worst = df;
                }
            }
        }
        bool ok = bad == 0;
        printf("%-12s M=%d d=%d w=%d (10 rows): %s", "perf-shape", M, d, w, ok ? "ok" : "FAIL");
        if (!ok) printf(" (bad=%d first=[%zu] worst %g)", bad, first, worst);
        printf("\n");
        cuda_free_all();
        if (!ok) return 1;
    }
    printf("sliding-window-attn: all ok\n");
    return 0;
}
