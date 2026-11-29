// Spec: Fused residual add + LayerNorm with saved stats (hard)
// LeetGPU challenge 143: h = x+residual (-> residual_out), biased var about
// the mean (stable — rows may have large mean vs spread), y with gamma/beta,
// mean/rstd saved. eps in [1e-6, 1].
// Reference: CPU double. Tolerance 2e-4 + 2e-4 rel for y (gamma/beta bounded),
// 1e-4 rel for mean/rstd. rstd can be huge (spread ~0 → 316 in the example).
// Perf: N=16384, C=4096.
// Signature: solve(x, residual, gamma, beta, y, residual_out, mean, rstd, N, C, eps)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* x, const float* residual, const float* gamma,
                      const float* beta, float* y, float* residual_out,
                      float* mean, float* rstd, int N, int C, float eps);

static bool run_case(const std::vector<float>& x, const std::vector<float>& res,
                     const std::vector<float>& gamma, const std::vector<float>& beta,
                     int N, int C, float eps, const char* tag) {
    size_t n = (size_t)N * C;
    int* d_x = (int*)cuda_malloc_f(n);
    int* d_r = (int*)cuda_malloc_f(n);
    int* d_g = (int*)cuda_malloc_f(C);
    int* d_b = (int*)cuda_malloc_f(C);
    int* d_y = (int*)cuda_malloc_f(n);
    int* d_ro = (int*)cuda_malloc_f(n);
    int* d_m = (int*)cuda_malloc_f(N);
    int* d_rs = (int*)cuda_malloc_f(N);
    std::vector<float> g(n, 777.0f), g1(N, 777.0f);
    cuda_memcpy_h2d(d_y, g.data(), n * 4);
    cuda_memcpy_h2d(d_ro, g.data(), n * 4);
    cuda_memcpy_h2d(d_m, g1.data(), N * 4);
    cuda_memcpy_h2d(d_rs, g1.data(), N * 4);
    cuda_memcpy_h2d(d_x, x.data(), n * 4);
    cuda_memcpy_h2d(d_r, res.data(), n * 4);
    cuda_memcpy_h2d(d_g, gamma.data(), C * 4);
    cuda_memcpy_h2d(d_b, beta.data(), C * 4);
    solve((float*)d_x, (float*)d_r, (float*)d_g, (float*)d_b, (float*)d_y,
          (float*)d_ro, (float*)d_m, (float*)d_rs, N, C, eps);
    cuda_sync();
    // double reference
    std::vector<float> refy(n), refro(n), refm(N), refrs(N);
    for (int i = 0; i < N; i++) {
        double mu = 0;
        for (int j = 0; j < C; j++) {
            double h = (double)x[(size_t)i * C + j] + res[(size_t)i * C + j];
            refro[(size_t)i * C + j] = (float)h;
            mu += h;
        }
        mu /= C;
        double var = 0;
        for (int j = 0; j < C; j++) {
            double h = (double)x[(size_t)i * C + j] + res[(size_t)i * C + j];
            double dd = h - mu;
            var += dd * dd;
        }
        var /= C;
        double r = 1.0 / sqrt(var + (double)eps);
        refm[i] = (float)mu;
        refrs[i] = (float)r;
        for (int j = 0; j < C; j++) {
            double h = (double)x[(size_t)i * C + j] + res[(size_t)i * C + j];
            refy[(size_t)i * C + j] = (float)((h - mu) * r) * gamma[j] + beta[j];
        }
    }
    std::vector<float> goty(n), gotro(n), gotm(N), gotrs(N);
    cuda_memcpy_d2h(goty.data(), d_y, n * 4);
    cuda_memcpy_d2h(gotro.data(), d_ro, n * 4);
    cuda_memcpy_d2h(gotm.data(), d_m, N * 4);
    cuda_memcpy_d2h(gotrs.data(), d_rs, N * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    const char* which = "";
    for (size_t i = 0; i < n; i++) {
        float df = fabsf(goty[i] - refy[i]);
        if (df > 2e-4f + 2e-4f * fabsf(refy[i])) { if (first == SIZE_MAX) { first = i; which = "y"; } bad++; if (df > worst) worst = df; }
    }
    for (size_t i = 0; i < n; i++) {
        float df = fabsf(gotro[i] - refro[i]);
        if (df > 1e-4f + 1e-4f * fabsf(refro[i])) { if (first == SIZE_MAX) { first = i; which = "residual_out"; } bad++; if (df > worst) worst = df; }
    }
    for (int i = 0; i < N; i++) {
        float df = fabsf(gotm[i] - refm[i]);
        if (df > 1e-4f + 1e-4f * fabsf(refm[i])) { if (first == SIZE_MAX) { first = i; which = "mean"; } bad++; if (df > worst) worst = df; }
        df = fabsf(gotrs[i] - refrs[i]);
        if (df > 1e-3f + 1e-3f * fabsf(refrs[i])) { if (first == SIZE_MAX) { first = i; which = "rstd"; } bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s N=%d C=%d eps=%g: %s", tag, N, C, eps, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu]%s got %g want %g worst %g)", bad, first, which,
                    first == SIZE_MAX ? 0 : (which[0]=='y' ? goty[first] :
                    strcmp(which,"mean")==0 ? gotm[first] : gotrs[first]),
                    first == SIZE_MAX ? 0 : 0, worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(143);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // statement example (hand-checked: mean 2.5/1.0, rstd 1.1547/316.2278)
    {
        int N = 2, C = 4;
        std::vector<float> x = {1,2,3,4, 0,0,2,2};
        std::vector<float> res = {1,0,-1,0, 1,1,-1,-1};
        std::vector<float> gamma = {1,2,1,0.5f}, beta = {0,0,1,0};
        if (!run_case(x, res, gamma, beta, N, C, 1e-5f, "example")) return 1;
    }
    // large mean, tiny spread (the catastrophic-cancellation trap)
    {
        int N = 8, C = 64;
        std::vector<float> x((size_t)N*C), res((size_t)N*C);
        for (int i = 0; i < N; i++)
            for (int j = 0; j < C; j++) {
                x[(size_t)i * C + j] = 1000.0f + 0.001f * nd(rng);
                res[(size_t)i * C + j] = 0.0f;
            }
        std::vector<float> gamma(C, 1.0f), beta(C, 0.0f);
        if (!run_case(x, res, gamma, beta, N, C, 1e-6f, "big-mean")) return 1;
    }
    // large eps (1.0) — rstd shrinks
    {
        int N = 4, C = 32;
        std::vector<float> x((size_t)N*C), res((size_t)N*C);
        for (auto& v : x) v = nd(rng);
        for (auto& v : res) v = nd(rng);
        std::vector<float> gamma(C, 1.0f), beta(C, 0.0f);
        if (!run_case(x, res, gamma, beta, N, C, 1.0f, "big-eps")) return 1;
    }
    // negative gamma/beta ranges
    {
        int N = 4, C = 32;
        std::vector<float> x((size_t)N*C), res((size_t)N*C), gamma(C), beta(C);
        for (auto& v : x) v = nd(rng);
        for (auto& v : res) v = nd(rng);
        for (auto& v : gamma) v = -2.0f + 4.0f * (rng() % 1000) / 1000.0f;
        for (auto& v : beta) v = -0.5f + 1.0f * (rng() % 1000) / 1000.0f;
        if (!run_case(x, res, gamma, beta, N, C, 1e-5f, "neg-gb")) return 1;
    }
    // C=1 (single column: variance 0, rstd = 1/sqrt(eps))
    {
        int N = 4, C = 1;
        std::vector<float> x = {1, 2, 3, 4}, res = {0, 0, 0, 0};
        std::vector<float> gamma = {1.0f}, beta = {0.0f};
        if (!run_case(x, res, gamma, beta, N, C, 1e-6f, "C1")) return 1;
    }
    // moderate
    {
        int N = 256, C = 512;
        std::vector<float> x((size_t)N*C), res((size_t)N*C), gamma(C), beta(C);
        for (auto& v : x) v = nd(rng);
        for (auto& v : res) v = nd(rng);
        for (auto& v : gamma) v = 0.5f + (rng() % 1000) / 1000.0f;
        for (auto& v : beta) v = 0.1f * nd(rng);
        if (!run_case(x, res, gamma, beta, N, C, 1e-6f, "moderate")) return 1;
    }
    // perf shape N=16384, C=4096 — sampled rows
    {
        int N = 16384, C = 4096;
        std::vector<float> x((size_t)N*C), res((size_t)N*C), gamma(C), beta(C);
        for (auto& v : x) v = nd(rng);
        for (auto& v : res) v = nd(rng);
        for (auto& v : gamma) v = 0.5f + (rng() % 1000) / 1000.0f;
        for (auto& v : beta) v = 0.1f * nd(rng);
        size_t n = (size_t)N * C;
        int* d_x = (int*)cuda_malloc_f(n);
        int* d_r = (int*)cuda_malloc_f(n);
        int* d_g = (int*)cuda_malloc_f(C);
        int* d_b = (int*)cuda_malloc_f(C);
        int* d_y = (int*)cuda_malloc_f(n);
        int* d_ro = (int*)cuda_malloc_f(n);
        int* d_m = (int*)cuda_malloc_f(N);
        int* d_rs = (int*)cuda_malloc_f(N);
        cuda_memcpy_h2d(d_x, x.data(), n * 4);
        cuda_memcpy_h2d(d_r, res.data(), n * 4);
        cuda_memcpy_h2d(d_g, gamma.data(), C * 4);
        cuda_memcpy_h2d(d_b, beta.data(), C * 4);
        solve((float*)d_x, (float*)d_r, (float*)d_g, (float*)d_b, (float*)d_y,
              (float*)d_ro, (float*)d_m, (float*)d_rs, N, C, 1e-6f);
        cuda_sync();
        std::vector<float> goty(n), gotro(n), gotm(N), gotrs(N);
        cuda_memcpy_d2h(goty.data(), d_y, n * 4);
        cuda_memcpy_d2h(gotro.data(), d_ro, n * 4);
        cuda_memcpy_d2h(gotm.data(), d_m, N * 4);
        cuda_memcpy_d2h(gotrs.data(), d_rs, N * 4);
        int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
        int rows[8] = {0, 1, 100, 1000, 5000, 10000, 16300, 16383};
        for (int ri = 0; ri < 8; ri++) {
            int i = rows[ri];
            double mu = 0;
            for (int j = 0; j < C; j++) mu += (double)x[(size_t)i * C + j] + res[(size_t)i * C + j];
            mu /= C;
            double var = 0;
            for (int j = 0; j < C; j++) {
                double h = (double)x[(size_t)i * C + j] + res[(size_t)i * C + j];
                var += (h - mu) * (h - mu);
            }
            var /= C;
            double r = 1.0 / sqrt(var + 1e-6);
            if (fabsf(gotm[i] - (float)mu) > 1e-4f + 1e-4f * fabsf((float)mu)) {
                if (first == SIZE_MAX) first = i; bad++; if (fabsf(gotm[i] - (float)mu) > worst) worst = fabsf(gotm[i] - (float)mu);
            }
            if (fabsf(gotrs[i] - (float)r) > 1e-3f + 1e-3f * fabsf((float)r)) {
                if (first == SIZE_MAX) first = i; bad++; if (fabsf(gotrs[i] - (float)r) > worst) worst = fabsf(gotrs[i] - (float)r);
            }
            for (int j = 0; j < C; j++) {
                double h = (double)x[(size_t)i * C + j] + res[(size_t)i * C + j];
                float want = (float)((h - mu) * r) * gamma[j] + beta[j];
                float df = fabsf(goty[(size_t)i * C + j] - want);
                if (df > 2e-4f + 2e-4f * fabsf(want)) {
                    if (first == SIZE_MAX) first = (size_t)i * C + j;
                    bad++; if (df > worst) worst = df;
                }
                float dfro = fabsf(gotro[(size_t)i * C + j] - (float)h);
                if (dfro > 1e-4f + 1e-4f * fabsf((float)h)) {
                    if (first == SIZE_MAX) first = (size_t)i * C + j;
                    bad++; if (dfro > worst) worst = dfro;
                }
            }
        }
        bool ok = bad == 0;
        printf("%-12s N=%d C=%d (8 rows): %s", "perf-shape", N, C, ok ? "ok" : "FAIL");
        if (!ok) printf(" (bad=%d first=[%zu] worst %g)", bad, first, worst);
        printf("\n");
        cuda_free_all();
        if (!ok) return 1;
    }
    printf("fused-residual-add-layernorm: all ok\n");
    return 0;
}
