// Spec: RMSNorm backward (medium)
// LeetGPU challenge 142: dx and dweight for RMSNorm, statistic recomputed.
// dx/dweight NOT zero-initialized by the harness — the solution must write every
// element. Tolerance 1e-4 relative (double-reference comparison).
// Perf: N=16384, C=4096.
// Signature: solve(x, weight, dy, dx, dweight, N, C, eps)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* x, const float* weight, const float* dy, float* dx,
                      float* dweight, int N, int C, float eps);

static bool run_case(const std::vector<float>& x, const std::vector<float>& weight,
                     const std::vector<float>& dy, int N, int C, float eps,
                     const char* tag) {
    int* d_x = (int*)cuda_malloc_f((size_t)N * C);
    int* d_w = (int*)cuda_malloc_f(C);
    int* d_dy = (int*)cuda_malloc_f((size_t)N * C);
    int* d_dx = (int*)cuda_malloc_f((size_t)N * C);
    int* d_dw = (int*)cuda_malloc_f(C);
    // fill dx/dweight with garbage to enforce "every element written"
    std::vector<float> garbage((size_t)N * C, 777.0f), garbage_c(C, 777.0f);
    cuda_memcpy_h2d(d_dx, garbage.data(), (size_t)N * C * 4);
    cuda_memcpy_h2d(d_dw, garbage_c.data(), C * 4);
    cuda_memcpy_h2d(d_x, x.data(), (size_t)N * C * 4);
    cuda_memcpy_h2d(d_w, weight.data(), C * 4);
    cuda_memcpy_h2d(d_dy, dy.data(), (size_t)N * C * 4);

    solve((float*)d_x, (float*)d_w, (float*)d_dy, (float*)d_dx, (float*)d_dw, N, C, eps);
    cuda_sync();

    // reference (double)
    std::vector<float> rdx((size_t)N * C), rdw(C);
    for (int i = 0; i < N; i++) {
        double ss = 0;
        for (int j = 0; j < C; j++) ss += (double)x[(size_t)i * C + j] * x[(size_t)i * C + j];
        double r = 1.0 / sqrt(ss / C + eps);
        double c = 0;
        for (int j = 0; j < C; j++)
            c += (double)dy[(size_t)i * C + j] * weight[j] * x[(size_t)i * C + j];
        c *= r / C;
        for (int j = 0; j < C; j++) {
            float g = dy[(size_t)i * C + j] * weight[j];
            float xhat = x[(size_t)i * C + j] * (float)r;
            rdx[(size_t)i * C + j] = (float)(r * (g - xhat * c));
        }
    }
    for (int j = 0; j < C; j++) {
        double t = 0;
        for (int i = 0; i < N; i++)
            t += (double)dy[(size_t)i * C + j] * x[(size_t)i * C + j] *
                 (1.0 / sqrt((double)[&] { double s = 0; for (int q = 0; q < C; q++) s += (double)x[(size_t)i * C + q] * x[(size_t)i * C + q]; return s / C; }() + eps));
        rdw[j] = (float)t;
    }

    std::vector<float> gdx((size_t)N * C), gdw(C);
    cuda_memcpy_d2h(gdx.data(), d_dx, (size_t)N * C * 4);
    cuda_memcpy_d2h(gdw.data(), d_dw, C * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < rdx.size(); i++) {
        float df = fabsf(gdx[i] - rdx[i]);
        if (df > 1e-4f + 1e-4f * fabsf(rdx[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    int badw = 0;
    for (int j = 0; j < C; j++) {
        float df = fabsf(gdw[j] - rdw[j]);
        if (df > 1e-3f + 1e-3f * fabsf(rdw[j])) badw++;
        if (df > worst) worst = df;
    }
    bool ok = bad == 0 && badw == 0;
    printf("%-12s N=%d C=%d: %s", tag, N, C, ok ? "ok" : "FAIL");
    if (!ok) printf(" (dx bad=%d first=[%zu] got %g want %g worst %g dw bad=%d)", bad, first,
                    first == SIZE_MAX ? 0.f : gdx[first], first == SIZE_MAX ? 0.f : rdx[first], worst, badw);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(41);
    std::uniform_real_distribution<float> xd(-250.0f, 250.0f);
    std::uniform_real_distribution<float> dd(-10.0f, 10.0f);
    std::uniform_real_distribution<float> wd(-2.0f, 2.0f);

    // statement example (hand-checked)
    {
        std::vector<float> x = {1, -1, 1, -1, 2, 0, 0, 0};
        std::vector<float> dy = {1, 1, 1, 1, 1, 0, 0, 1};
        std::vector<float> w = {1, 2, 0.5f, 1};
        std::vector<float> wdx = {1.375f, 1.625f, 0.875f, 0.625f, 0, 0, 0, 1};
        std::vector<float> wdw = {3, -1, 1, -1};
        int* d_x = (int*)cuda_malloc_f(8); int* d_w = (int*)cuda_malloc_f(4);
        int* d_dy = (int*)cuda_malloc_f(8); int* d_dx = (int*)cuda_malloc_f(8);
        int* d_dw = (int*)cuda_malloc_f(4);
        std::vector<float> g8(8, 777.0f), g4(4, 777.0f);
        cuda_memcpy_h2d(d_dx, g8.data(), 32); cuda_memcpy_h2d(d_dw, g4.data(), 16);
        cuda_memcpy_h2d(d_x, x.data(), 32); cuda_memcpy_h2d(d_w, w.data(), 16);
        cuda_memcpy_h2d(d_dy, dy.data(), 32);
        solve((float*)d_x, (float*)d_w, (float*)d_dy, (float*)d_dx, (float*)d_dw, 2, 4, 1e-5f);
        cuda_sync();
        std::vector<float> gd(8), gw(4);
        cuda_memcpy_d2h(gd.data(), d_dx, 32); cuda_memcpy_d2h(gw.data(), d_dw, 16);
        bool ok = true;
        for (int i = 0; i < 8; i++)
            if (fabsf(gd[i] - wdx[i]) > 1e-4f) { printf("example: dx[%d] got %g want %g\n", i, gd[i], wdx[i]); ok = false; }
        for (int i = 0; i < 4; i++)
            if (fabsf(gw[i] - wdw[i]) > 1e-4f) { printf("example: dw[%d] got %g want %g\n", i, gw[i], wdw[i]); ok = false; }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // tiny shapes
    if (!run_case({3.0f}, {1.0f}, {2.0f}, 1, 1, 1e-5f, "1x1")) return 1;
    {
        int N = 2, C = 3;
        std::vector<float> x((size_t)N * C), dy((size_t)N * C), w(C);
        for (auto& v : x) v = xd(rng);
        for (auto& v : dy) v = dd(rng);
        for (auto& v : w) v = wd(rng);
        if (!run_case(x, w, dy, N, C, 1e-5f, "2x3")) return 1;
    }
    // C not multiple of block, N odd
    {
        int N = 7, C = 61;
        std::vector<float> x((size_t)N * C), dy((size_t)N * C), w(C);
        for (auto& v : x) v = xd(rng);
        for (auto& v : dy) v = dd(rng);
        for (auto& v : w) v = wd(rng);
        if (!run_case(x, w, dy, N, C, 1.0f, "7x61")) return 1;
    }
    // C = 16384 (max, smem limit case)
    {
        int N = 3, C = 16384;
        std::vector<float> x((size_t)N * C), dy((size_t)N * C), w(C);
        for (auto& v : x) v = xd(rng);
        for (auto& v : dy) v = dd(rng);
        for (auto& v : w) v = wd(rng);
        if (!run_case(x, w, dy, N, C, 1e-6f, "c16384")) return 1;
    }
    // perf shape
    {
        int N = 16384, C = 4096;
        std::vector<float> x((size_t)N * C), dy((size_t)N * C), w(C);
        for (auto& v : x) v = xd(rng);
        for (auto& v : dy) v = dd(rng);
        for (auto& v : w) v = wd(rng);
        if (!run_case(x, w, dy, N, C, 1e-5f, "perf-shape")) return 1;
    }
    printf("rms-norm-backward: all ok\n");
    return 0;
}
