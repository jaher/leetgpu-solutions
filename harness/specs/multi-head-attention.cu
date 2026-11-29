// Spec: Multi-head self-attention (hard)
// LeetGPU challenge 12: per-head softmax(Q_i K_i^T / sqrt(dk)) V_i, column-sliced
// Q/K/V, concatenated output. Full (non-causal) attention.
// Tolerance 1e-3 (fp32 flash softmax).
// Perf: N=1024, d_model=1024.
// Signature: solve(Q, K, V, output, N, d_model, h)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int N,
                      int d_model, int h);

static bool run_case(const std::vector<float>& Q, const std::vector<float>& K,
                     const std::vector<float>& V, int N, int d_model, int h,
                     const char* tag) {
    int dk = d_model / h;
    int* d_Q = (int*)cuda_malloc_f((size_t)N * d_model);
    int* d_K = (int*)cuda_malloc_f((size_t)N * d_model);
    int* d_V = (int*)cuda_malloc_f((size_t)N * d_model);
    int* d_out = (int*)cuda_malloc_f((size_t)N * d_model);
    std::vector<float> g((size_t)N * d_model, 777.0f);
    cuda_memcpy_h2d(d_out, g.data(), (size_t)N * d_model * 4);
    cuda_memcpy_h2d(d_Q, Q.data(), (size_t)N * d_model * 4);
    cuda_memcpy_h2d(d_K, K.data(), (size_t)N * d_model * 4);
    cuda_memcpy_h2d(d_V, V.data(), (size_t)N * d_model * 4);
    solve((float*)d_Q, (float*)d_K, (float*)d_V, (float*)d_out, N, d_model, h);
    cuda_sync();
    std::vector<float> got((size_t)N * d_model);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)N * d_model * 4);
    // double reference
    std::vector<float> ref((size_t)N * d_model);
    double scale = 1.0 / sqrt((double)dk);
    std::vector<double> sc(N), mx(N);
    std::vector<double> acc(dk);
    for (int head = 0; head < h; head++) {
        int off = head * dk;
        for (int i = 0; i < N; i++) {
            double m = -1e300;
            for (int j = 0; j < N; j++) {
                double s = 0;
                for (int c = 0; c < dk; c++)
                    s += (double)Q[(size_t)i * d_model + off + c] * K[(size_t)j * d_model + off + c];
                s *= scale;
                sc[j] = s;
                if (s > m) m = s;
            }
            mx[i] = m;
            double L = 0;
            for (int j = 0; j < N; j++) { sc[j] = exp(sc[j] - m); L += sc[j]; }
            for (int c = 0; c < dk; c++) acc[c] = 0;
            for (int j = 0; j < N; j++)
                for (int c = 0; c < dk; c++)
                    acc[c] += sc[j] * V[(size_t)j * d_model + off + c];
            for (int c = 0; c < dk; c++)
                ref[(size_t)i * d_model + off + c] = (float)(acc[c] / L);
        }
    }
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 1e-3f + 1e-3f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s N=%d dm=%d h=%d: %s", tag, N, d_model, h, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first], first == SIZE_MAX ? 0.f : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);

    // statement example 1: N=2, dm=4, h=2
    {
        std::vector<float> Q = {1, 0, 2, 3, 4, 5, 6, 7};
        std::vector<float> K = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<float> V = {0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f};
        std::vector<float> want = {2.39f, 2.89f, 3.50f, 4.00f, 2.50f, 3.00f, 3.50f, 4.00f};
        int* d_Q = (int*)cuda_malloc_f(8); int* d_K = (int*)cuda_malloc_f(8);
        int* d_V = (int*)cuda_malloc_f(8); int* d_out = (int*)cuda_malloc_f(8);
        cuda_memcpy_h2d(d_Q, Q.data(), 32); cuda_memcpy_h2d(d_K, K.data(), 32);
        cuda_memcpy_h2d(d_V, V.data(), 32);
        solve((float*)d_Q, (float*)d_K, (float*)d_V, (float*)d_out, 2, 4, 2);
        cuda_sync();
        std::vector<float> got(8);
        cuda_memcpy_d2h(got.data(), d_out, 32);
        bool ok = true;
        for (int i = 0; i < 8; i++)
            if (fabsf(got[i] - want[i]) > 5e-3f) { printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false; }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // single token single head
    {
        std::vector<float> Q = {1, 1}, K = {2, 0}, V = {3, -1};
        if (!run_case(Q, K, V, 1, 2, 1, "n1")) return 1;
    }
    // odd dk (scalar path): d_model=6, h=3 -> dk=2; and d_model=12 h=3 -> dk=4 (f4)
    {
        int N = 8, dm = 6, h = 3;
        std::vector<float> Q((size_t)N * dm), K((size_t)N * dm), V((size_t)N * dm);
        for (auto& v : Q) v = d(rng);
        for (auto& v : K) v = d(rng);
        for (auto& v : V) v = d(rng);
        if (!run_case(Q, K, V, N, dm, h, "dk2-scalar")) return 1;
    }
    // dk=64 (f4 path), h=16
    {
        int N = 64, dm = 1024, h = 16;
        std::vector<float> Q((size_t)N * dm), K((size_t)N * dm), V((size_t)N * dm);
        for (auto& v : Q) v = d(rng);
        for (auto& v : K) v = d(rng);
        for (auto& v : V) v = d(rng);
        if (!run_case(Q, K, V, N, dm, h, "dk64-h16")) return 1;
    }
    // dk=32, h=8, moderate N
    {
        int N = 256, dm = 256, h = 8;
        std::vector<float> Q((size_t)N * dm), K((size_t)N * dm), V((size_t)N * dm);
        for (auto& v : Q) v = d(rng);
        for (auto& v : K) v = d(rng);
        for (auto& v : V) v = d(rng);
        if (!run_case(Q, K, V, N, dm, h, "dk32-h8")) return 1;
    }
    // wide head (dk=512 > 128): two-pass fallback
    {
        int N = 16, dm = 1024, h = 2;
        std::vector<float> Q((size_t)N * dm), K((size_t)N * dm), V((size_t)N * dm);
        for (auto& v : Q) v = d(rng);
        for (auto& v : K) v = d(rng);
        for (auto& v : V) v = d(rng);
        if (!run_case(Q, K, V, N, dm, h, "dk512-wide")) return 1;
    }
    // perf shape: N=1024, dm=1024, h=16 (reference is O(N^2*dm) = 1e9 doubles — ~30s)
    {
        int N = 1024, dm = 1024, h = 16;
        std::vector<float> Q((size_t)N * dm), K((size_t)N * dm), V((size_t)N * dm);
        for (auto& v : Q) v = d(rng);
        for (auto& v : K) v = d(rng);
        for (auto& v : V) v = d(rng);
        if (!run_case(Q, K, V, N, dm, h, "perf-shape")) return 1;
    }
    printf("multi-head-attention: all ok\n");
    return 0;
}
