// Spec: Linear attention (hard)
// LeetGPU challenge 56: O = phi(Q)(phi(K)^T V) / (phi(Q) sum phi(K_j)), phi = ELU+1.
// Reference: CPU double. Tolerance 2e-3 + 2e-3 rel (fp32 chain, M up to 10000-term
// reductions — fp64 kernel accumulation keeps the sum exact vs the double ref).
// Perf: M=10000.
// Signature: solve(Q, K, V, output, M, d)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* Q, const float* K, const float* V,
                      float* output, int M, int d);

static double phi(double x) { return x > 0 ? x + 1.0 : exp(x); }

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
    // double reference
    std::vector<double> Qp(n), Kp(n);
    for (size_t i = 0; i < n; i++) { Qp[i] = phi(Q[i]); Kp[i] = phi(K[i]); }
    std::vector<double> KV((size_t)d * d, 0.0), ksum(d, 0.0);
    for (int m = 0; m < M; m++)
        for (int k = 0; k < d; k++) {
            ksum[k] += Kp[(size_t)m * d + k];
            for (int c = 0; c < d; c++)
                KV[(size_t)k * d + c] += Kp[(size_t)m * d + k] * V[(size_t)m * d + c];
        }
    std::vector<float> ref(n);
    for (int m = 0; m < M; m++) {
        double den = 0;
        for (int k = 0; k < d; k++) den += Qp[(size_t)m * d + k] * ksum[k];
        for (int c = 0; c < d; c++) {
            double num = 0;
            for (int k = 0; k < d; k++)
                num += Qp[(size_t)m * d + k] * KV[(size_t)k * d + c];
            ref[(size_t)m * d + c] = (float)(num / den);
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
    std::mt19937 rng(56);
    std::uniform_real_distribution<float> ud(-100.0f, 100.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // statement example 1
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
    // M=1
    {
        int M = 1, d = 8;
        std::vector<float> Q(M*d), K(M*d), V(M*d);
        for (auto& v : Q) v = ud(rng);
        for (auto& v : K) v = ud(rng);
        for (auto& v : V) v = ud(rng);
        if (!run_case(Q, K, V, M, d, "single-row")) return 1;
    }
    // negative-dominant K (phi -> exp branch, values near 0)
    {
        int M = 32, d = 16;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = -fabsf(nd(rng)) - 0.5f;
        for (auto& v : V) v = nd(rng);
        if (!run_case(Q, K, V, M, d, "neg-K")) return 1;
    }
    // full-range extremes ([-100, 100] per statement)
    {
        int M = 64, d = 32;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = ud(rng);
        for (auto& v : K) v = ud(rng);
        for (auto& v : V) v = ud(rng);
        if (!run_case(Q, K, V, M, d, "extremes")) return 1;
    }
    // odd d
    {
        int M = 8, d = 7;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        if (!run_case(Q, K, V, M, d, "odd-d")) return 1;
    }
    // d=128 max
    {
        int M = 32, d = 128;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = ud(rng);
        for (auto& v : K) v = ud(rng);
        for (auto& v : V) v = ud(rng);
        if (!run_case(Q, K, V, M, d, "d128")) return 1;
    }
    // moderate
    {
        int M = 512, d = 64;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = ud(rng);
        for (auto& v : K) v = ud(rng);
        for (auto& v : V) v = ud(rng);
        if (!run_case(Q, K, V, M, d, "moderate")) return 1;
    }
    // perf shape M=10000, d=128 — sampled rows
    {
        int M = 10000, d = 128;
        std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d);
        for (auto& v : Q) v = ud(rng);
        for (auto& v : K) v = ud(rng);
        for (auto& v : V) v = ud(rng);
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
        // reference: full ksum/KV (O(M*d^2) = 1.6e8 — ok), sampled output rows
        std::vector<double> Qp(n), Kp(n);
        for (size_t i = 0; i < n; i++) { Qp[i] = phi(Q[i]); Kp[i] = phi(K[i]); }
        std::vector<double> KV((size_t)d * d, 0.0), ksum(d, 0.0);
        for (int m = 0; m < M; m++)
            for (int k = 0; k < d; k++) {
                ksum[k] += Kp[(size_t)m * d + k];
                for (int c = 0; c < d; c++)
                    KV[(size_t)k * d + c] += Kp[(size_t)m * d + k] * V[(size_t)m * d + c];
            }
        int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
        int rows[8] = {0, 1, 100, 1000, 3000, 6000, 9000, 9999};
        for (int ri = 0; ri < 8; ri++) {
            int m = rows[ri];
            double den = 0;
            for (int k = 0; k < d; k++) den += Qp[(size_t)m * d + k] * ksum[k];
            for (int c = 0; c < d; c++) {
                double num = 0;
                for (int k = 0; k < d; k++)
                    num += Qp[(size_t)m * d + k] * KV[(size_t)k * d + c];
                float want = (float)(num / den);
                float df = fabsf(got[(size_t)m * d + c] - want);
                if (df > 2e-3f + 2e-3f * fabsf(want)) {
                    if (first == SIZE_MAX) first = (size_t)m * d + c;
                    bad++; if (df > worst) worst = df;
                }
            }
        }
        bool ok = bad == 0;
        printf("%-12s M=%d d=%d (8 rows): %s", "perf-shape", M, d, ok ? "ok" : "FAIL");
        if (!ok) printf(" (bad=%d first=[%zu] worst %g)", bad, first, worst);
        printf("\n");
        cuda_free_all();
        if (!ok) return 1;
    }
    printf("linear-attention: all ok\n");
    return 0;
}
