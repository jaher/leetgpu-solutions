// Spec: Fused AdamW (medium)
// LeetGPU challenge 127: one in-place AdamW step over params/grad/m/v.
// Order: decoupled weight decay on pre-update params first, then moment updates,
// bias-corrected adaptive step. Tolerance 1e-5 absolute + relative (float ops).
// Perf: N=16,777,216, t=1000.
// Signature: solve(params, grad, m, v, N, lr, beta1, beta2, eps, weight_decay, t)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(float* params, const float* grad, float* m, float* v, int N, float lr,
                      float beta1, float beta2, float eps, float weight_decay, int t);

static bool run_case(std::vector<float> params, std::vector<float> grad,
                     std::vector<float> m, std::vector<float> v,
                     int N, float lr, float b1, float b2, float eps, float wd, int t,
                     const char* tag) {
    float* d_p = cuda_malloc_f(N);
    float* d_g = cuda_malloc_f(N);
    float* d_m = cuda_malloc_f(N);
    float* d_v = cuda_malloc_f(N);
    cuda_memcpy_h2d(d_p, params.data(), N * 4);
    cuda_memcpy_h2d(d_g, grad.data(), N * 4);
    cuda_memcpy_h2d(d_m, m.data(), N * 4);
    cuda_memcpy_h2d(d_v, v.data(), N * 4);
    solve(d_p, d_g, d_m, d_v, N, lr, b1, b2, eps, wd, t);
    cuda_sync();
    // reference (double)
    float bc1 = 1.0f - powf(b1, (float)t), bc2 = 1.0f - powf(b2, (float)t);
    std::vector<float> rp(N), rm(N), rv(N);
    for (int i = 0; i < N; i++) {
        double p = (double)params[i] * (1.0 - (double)lr * wd);
        double mn = (double)b1 * m[i] + (1.0 - b1) * grad[i];
        double vn = (double)b2 * v[i] + (1.0 - b2) * grad[i] * grad[i];
        double step = (double)lr * (mn / bc1) / (sqrt(vn / bc2) + eps);
        rp[i] = (float)(p - step); rm[i] = (float)mn; rv[i] = (float)vn;
    }
    std::vector<float> gp(N), gm(N), gv(N);
    cuda_memcpy_d2h(gp.data(), d_p, N * 4);
    cuda_memcpy_d2h(gm.data(), d_m, N * 4);
    cuda_memcpy_d2h(gv.data(), d_v, N * 4);
    int bad = 0; int first = -1; float worst = 0.0f;
    auto chk = [&](const std::vector<float>& g, const std::vector<float>& r) {
        for (int i = 0; i < N; i++) {
            float d = fabsf(g[i] - r[i]);
            if (d > 1e-5f + 1e-5f * fabsf(r[i])) { if (first < 0) first = i; bad++; if (d > worst) worst = d; }
        }
    };
    chk(gp, rp); chk(gm, rm); chk(gv, rv);
    bool ok = bad == 0;
    printf("%-14s N=%d t=%d: %s", tag, N, t, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=%d got %g want %g worst %g)", bad, first,
                    first < 0 ? 0.f : gp[first], first < 0 ? 0.f : rp[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(31);
    std::uniform_real_distribution<float> pd(-10.0f, 10.0f);
    std::uniform_real_distribution<float> md(-1.0f, 1.0f);
    std::uniform_real_distribution<float> vd(0.0f, 1.0f);

    // example 1: t=1, wd=0
    if (!run_case({1.0f, -1.0f}, {0.1f, -0.1f}, {0.0f, 0.0f}, {0.0f, 0.0f},
                  2, 0.1f, 0.9f, 0.999f, 1e-8f, 0.0f, 1, "example1")) return 1;
    // example 2: wd=0.01
    if (!run_case({1.0f}, {0.5f}, {0.0f}, {0.0f},
                  1, 0.1f, 0.9f, 0.999f, 1e-8f, 0.01f, 1, "example2")) return 1;
    // t=1000 (perf shape t), warm moments
    {
        int N = 1024;
        std::vector<float> p(N), g(N), m(N), v(N);
        for (int i = 0; i < N; i++) { p[i] = pd(rng); g[i] = pd(rng); m[i] = md(rng); v[i] = vd(rng); }
        if (!run_case(p, g, m, v, N, 0.001f, 0.9f, 0.999f, 1e-8f, 0.1f, 1000, "t1000")) return 1;
    }
    // N not divisible by 4 (scalar path)
    {
        int N = 7;
        std::vector<float> p(N), g(N), m(N), v(N);
        for (int i = 0; i < N; i++) { p[i] = pd(rng); g[i] = pd(rng); m[i] = md(rng); v[i] = vd(rng); }
        if (!run_case(p, g, m, v, N, 0.5f, 0.5f, 0.5f, 1e-2f, 1.0f, 3, "n7-scalar")) return 1;
    }
    // beta1 = beta2 = 0 (pure SGD-like), big lr, wd=1
    {
        int N = 100;
        std::vector<float> p(N), g(N), m(N), v(N);
        for (int i = 0; i < N; i++) { p[i] = pd(rng); g[i] = pd(rng); m[i] = md(rng); v[i] = vd(rng); }
        if (!run_case(p, g, m, v, N, 1.0f, 0.0f, 0.0f, 1e-12f, 1.0f, 2, "b0-wd1")) return 1;
    }
    // perf shape
    {
        int N = 16777216;
        std::vector<float> p(N), g(N), m(N), v(N);
        for (int i = 0; i < N; i++) { p[i] = pd(rng); g[i] = pd(rng); m[i] = md(rng); v[i] = vd(rng); }
        if (!run_case(p, g, m, v, N, 0.001f, 0.9f, 0.999f, 1e-8f, 0.01f, 1000, "perf-16M")) return 1;
    }
    printf("fused-adamw: all ok\n");
    return 0;
}
