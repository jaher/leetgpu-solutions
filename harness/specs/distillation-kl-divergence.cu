// Spec: Distillation KL divergence (medium)
// LeetGPU challenge 150: per-row forward KL(teacher || student) with temperature.
// Logits ±500, T in [0.5, 10]. kl NOT zero-initialized. Tolerance 1e-3 (fp32
// online softmax over V=128k accumulates ~1e-4).
// Perf: N=2048, V=128256, T=2.
// Signature: solve(teacher_logits, student_logits, kl, N, V, temperature)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* teacher_logits, const float* student_logits, float* kl, int N,
                      int V, float temperature);

static bool run_case(const std::vector<float>& tl, const std::vector<float>& sl,
                     int N, int V, float T, const char* tag) {
    int* d_t = (int*)cuda_malloc_f((size_t)N * V);
    int* d_s = (int*)cuda_malloc_f((size_t)N * V);
    int* d_kl = (int*)cuda_malloc_f(N);
    std::vector<float> g(N, 777.0f);
    cuda_memcpy_h2d(d_kl, g.data(), N * 4);
    cuda_memcpy_h2d(d_t, tl.data(), (size_t)N * V * 4);
    cuda_memcpy_h2d(d_s, sl.data(), (size_t)N * V * 4);
    solve((float*)d_t, (float*)d_s, (float*)d_kl, N, V, T);
    cuda_sync();
    // double reference
    std::vector<float> ref(N);
    for (int i = 0; i < N; i++) {
        double ma = -1e300, mb = -1e300;
        for (int j = 0; j < V; j++) {
            double a = tl[(size_t)i * V + j] / T, b = sl[(size_t)i * V + j] / T;
            if (a > ma) ma = a;
            if (b > mb) mb = b;
        }
        double la = 0, lb = 0, s = 0;
        for (int j = 0; j < V; j++) {
            double a = tl[(size_t)i * V + j] / T, b = sl[(size_t)i * V + j] / T;
            double ea = exp(a - ma), eb = exp(b - mb);
            la += ea; lb += eb;
            s += ea * (a - b);
        }
        ref[i] = (float)(s / la + (mb - ma) + log(lb / la));
    }
    std::vector<float> gkl(N);
    cuda_memcpy_d2h(gkl.data(), d_kl, N * 4);
    int bad = 0; int first = -1; float worst = 0.0f;
    for (int i = 0; i < N; i++) {
        float df = fabsf(gkl[i] - ref[i]);
        if (df > 1e-3f + 1e-3f * fabsf(ref[i])) { if (first < 0) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s N=%d V=%d T=%g: %s", tag, N, V, T, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=%d got %g want %g worst %g)", bad, first,
                    first < 0 ? 0.f : gkl[first], first < 0 ? 0.f : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(47);
    std::uniform_real_distribution<float> ld(-500.0f, 500.0f);
    std::uniform_real_distribution<float> sd(-5.0f, 5.0f);

    // statement example 1 (T=1): teacher [1,2,3] vs student [3,2,1]
    {
        std::vector<float> tl = {1, 2, 3, 0, 0, 0};
        std::vector<float> sl = {3, 2, 1, 0, 0, 0};
        int* d_t = (int*)cuda_malloc_f(6); int* d_s = (int*)cuda_malloc_f(6);
        int* d_kl = (int*)cuda_malloc_f(2);
        std::vector<float> g(2, 777.0f);
        cuda_memcpy_h2d(d_kl, g.data(), 8);
        cuda_memcpy_h2d(d_t, tl.data(), 24); cuda_memcpy_h2d(d_s, sl.data(), 24);
        solve((float*)d_t, (float*)d_s, (float*)d_kl, 2, 3, 1.0f);
        cuda_sync();
        std::vector<float> got(2), want = {1.1504f, 0.0f};
        cuda_memcpy_d2h(got.data(), d_kl, 8);
        bool ok = true;
        for (int i = 0; i < 2; i++)
            if (fabsf(got[i] - want[i]) > 1e-3f) { printf("example1: [%d] got %g want %g\n", i, got[i], want[i]); ok = false; }
        printf("%-12s %s\n", "example1", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // example 2 (T=2): 0.3202
    {
        std::vector<float> tl = {1, 2, 3, 0, 0, 0};
        std::vector<float> sl = {3, 2, 1, 0, 0, 0};
        int* d_t = (int*)cuda_malloc_f(6); int* d_s = (int*)cuda_malloc_f(6);
        int* d_kl = (int*)cuda_malloc_f(2);
        std::vector<float> g(2, 777.0f);
        cuda_memcpy_h2d(d_kl, g.data(), 8);
        cuda_memcpy_h2d(d_t, tl.data(), 24); cuda_memcpy_h2d(d_s, sl.data(), 24);
        solve((float*)d_t, (float*)d_s, (float*)d_kl, 2, 3, 2.0f);
        cuda_sync();
        std::vector<float> got(2), want = {0.3202f, 0.0f};
        cuda_memcpy_d2h(got.data(), d_kl, 8);
        bool ok = true;
        for (int i = 0; i < 2; i++)
            if (fabsf(got[i] - want[i]) > 1e-3f) { printf("example2: [%d] got %g want %g\n", i, got[i], want[i]); ok = false; }
        printf("%-12s %s\n", "example2", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // identical distributions -> 0
    {
        std::vector<float> t = {0.5f, -1.0f, 2.0f}, s = t;
        if (!run_case(t, s, 1, 3, 1.0f, "identical")) return 1;
    }
    // extreme logits (±500) — overflow would break an unstable implementation
    {
        std::vector<float> t = {500.0f, -500.0f, 499.0f}, s = {-500.0f, 500.0f, 0.0f};
        if (!run_case(t, s, 1, 3, 0.5f, "extreme-500")) return 1;
    }
    // moderate random
    {
        int N = 5, V = 64;
        std::vector<float> t((size_t)N * V), s((size_t)N * V);
        for (auto& v : t) v = sd(rng) * 100;
        for (auto& v : s) v = sd(rng) * 100;
        if (!run_case(t, s, N, V, 2.0f, "moderate")) return 1;
    }
    // V not multiple of block
    {
        int N = 3, V = 257;
        std::vector<float> t((size_t)N * V), s((size_t)N * V);
        for (auto& v : t) v = sd(rng) * 30;
        for (auto& v : s) v = sd(rng) * 30;
        if (!run_case(t, s, N, V, 1.5f, "v257")) return 1;
    }
    // perf shape
    {
        int N = 2048, V = 128256;
        std::vector<float> t((size_t)N * V), s((size_t)N * V);
        for (auto& v : t) v = sd(rng) * 30;
        for (auto& v : s) v = sd(rng) * 30;
        if (!run_case(t, s, N, V, 2.0f, "perf-shape")) return 1;
    }
    printf("distillation-kl-divergence: all ok\n");
    return 0;
}
