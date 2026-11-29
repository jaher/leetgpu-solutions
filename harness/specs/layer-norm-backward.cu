// Spec: LayerNorm backward (medium)
// LeetGPU challenge 144: dx, dgamma, dbeta given forward mean/rstd.
// Outputs NOT zero-initialized — every element must be written (spec pre-fills 777).
// Perf: N=16384, C=4096.
// Signature: solve(x, gamma, mean, rstd, dy, dx, dgamma, dbeta, N, C)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* x, const float* gamma, const float* mean, const float* rstd,
                      const float* dy, float* dx, float* dgamma, float* dbeta, int N, int C);

static bool run_case(const std::vector<float>& x, const std::vector<float>& gamma,
                     const std::vector<float>& mean, const std::vector<float>& rstd,
                     const std::vector<float>& dy, int N, int C, const char* tag) {
    int* d_x = (int*)cuda_malloc_f((size_t)N * C);
    int* d_g = (int*)cuda_malloc_f(C);
    int* d_mu = (int*)cuda_malloc_f(N);
    int* d_r = (int*)cuda_malloc_f(N);
    int* d_dy = (int*)cuda_malloc_f((size_t)N * C);
    int* d_dx = (int*)cuda_malloc_f((size_t)N * C);
    int* d_dg = (int*)cuda_malloc_f(C);
    int* d_db = (int*)cuda_malloc_f(C);
    std::vector<float> gbig((size_t)N * C, 777.0f), gc(C, 777.0f);
    cuda_memcpy_h2d(d_dx, gbig.data(), (size_t)N * C * 4);
    cuda_memcpy_h2d(d_dg, gc.data(), C * 4);
    cuda_memcpy_h2d(d_db, gc.data(), C * 4);
    cuda_memcpy_h2d(d_x, x.data(), (size_t)N * C * 4);
    cuda_memcpy_h2d(d_g, gamma.data(), C * 4);
    cuda_memcpy_h2d(d_mu, mean.data(), N * 4);
    cuda_memcpy_h2d(d_r, rstd.data(), N * 4);
    cuda_memcpy_h2d(d_dy, dy.data(), (size_t)N * C * 4);

    solve((float*)d_x, (float*)d_g, (float*)d_mu, (float*)d_r, (float*)d_dy,
          (float*)d_dx, (float*)d_dg, (float*)d_db, N, C);
    cuda_sync();

    std::vector<float> rdx((size_t)N * C), rdg(C), rdb(C);
    for (int i = 0; i < N; i++) {
        double m1 = 0, m2 = 0;
        for (int j = 0; j < C; j++) {
            float xhat = (x[(size_t)i * C + j] - mean[i]) * rstd[i];
            float g = dy[(size_t)i * C + j] * gamma[j];
            m1 += g; m2 += (double)g * xhat;
        }
        m1 /= C; m2 /= C;
        for (int j = 0; j < C; j++) {
            float xhat = (x[(size_t)i * C + j] - mean[i]) * rstd[i];
            float g = dy[(size_t)i * C + j] * gamma[j];
            rdx[(size_t)i * C + j] = (float)(rstd[i] * (g - m1 - xhat * m2));
        }
    }
    for (int j = 0; j < C; j++) {
        double a = 0, b = 0;
        for (int i = 0; i < N; i++) {
            float xhat = (x[(size_t)i * C + j] - mean[i]) * rstd[i];
            a += (double)dy[(size_t)i * C + j] * xhat;
            b += dy[(size_t)i * C + j];
        }
        rdg[j] = (float)a; rdb[j] = (float)b;
    }
    std::vector<float> gdx((size_t)N * C), gdg(C), gdb(C);
    cuda_memcpy_d2h(gdx.data(), d_dx, (size_t)N * C * 4);
    cuda_memcpy_d2h(gdg.data(), d_dg, C * 4);
    cuda_memcpy_d2h(gdb.data(), d_db, C * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < rdx.size(); i++) {
        float df = fabsf(gdx[i] - rdx[i]);
        if (df > 1e-4f + 1e-4f * fabsf(rdx[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    int badp = 0;
    for (int j = 0; j < C; j++) {
        if (fabsf(gdg[j] - rdg[j]) > 1e-3f + 1e-3f * fabsf(rdg[j])) badp++;
        if (fabsf(gdb[j] - rdb[j]) > 1e-3f + 1e-3f * fabsf(rdb[j])) badp++;
        if (fabsf(gdg[j] - rdg[j]) > worst) worst = fabsf(gdg[j] - rdg[j]);
    }
    bool ok = bad == 0 && badp == 0;
    printf("%-12s N=%d C=%d: %s", tag, N, C, ok ? "ok" : "FAIL");
    if (!ok) printf(" (dx bad=%d first=[%zu] got %g want %g worst %g param bad=%d)", bad, first,
                    first == SIZE_MAX ? 0.f : gdx[first], first == SIZE_MAX ? 0.f : rdx[first], worst, badp);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(43);
    std::uniform_real_distribution<float> xd(-250.0f, 250.0f);
    std::uniform_real_distribution<float> dd(-10.0f, 10.0f);
    std::uniform_real_distribution<float> wd(-2.0f, 2.0f);

    // statement example (hand-checked)
    {
        std::vector<float> x = {1, 2, 3, 4, -1, 0, 0, 1};
        std::vector<float> gamma = {1, 1, 1, 1};
        std::vector<float> mean = {2.5f, 0.0f};
        std::vector<float> rstd = {0.8944f, 1.4142f};
        std::vector<float> dy = {1, 1, 1, 1, 1, 0, 0, 1};
        int* d_x = (int*)cuda_malloc_f(8); int* d_g = (int*)cuda_malloc_f(4);
        int* d_mu = (int*)cuda_malloc_f(2); int* d_r = (int*)cuda_malloc_f(2);
        int* d_dy = (int*)cuda_malloc_f(8); int* d_dx = (int*)cuda_malloc_f(8);
        int* d_dg = (int*)cuda_malloc_f(4); int* d_db = (int*)cuda_malloc_f(4);
        std::vector<float> g8(8, 777.f), g4(4, 777.f), g2(2, 777.f);
        cuda_memcpy_h2d(d_dx, g8.data(), 32); cuda_memcpy_h2d(d_dg, g4.data(), 16);
        cuda_memcpy_h2d(d_db, g4.data(), 16);
        cuda_memcpy_h2d(d_x, x.data(), 32); cuda_memcpy_h2d(d_g, gamma.data(), 16);
        cuda_memcpy_h2d(d_mu, mean.data(), 8); cuda_memcpy_h2d(d_r, rstd.data(), 8);
        cuda_memcpy_h2d(d_dy, dy.data(), 32);
        solve((float*)d_x, (float*)d_g, (float*)d_mu, (float*)d_r, (float*)d_dy,
              (float*)d_dx, (float*)d_dg, (float*)d_db, 2, 4);
        cuda_sync();
        std::vector<float> wdx = {0, 0, 0, 0, 0.7071f, -0.7071f, -0.7071f, 0.7071f};
        std::vector<float> wdg = {-2.7559f, -0.4472f, 0.4472f, 2.7559f};
        std::vector<float> wdb = {2, 1, 1, 2};
        std::vector<float> gd(8), gg(4), gb(4);
        cuda_memcpy_d2h(gd.data(), d_dx, 32); cuda_memcpy_d2h(gg.data(), d_dg, 16);
        cuda_memcpy_d2h(gb.data(), d_db, 16);
        bool ok = true;
        for (int i = 0; i < 8; i++) if (fabsf(gd[i] - wdx[i]) > 1e-3f) { printf("example: dx[%d] got %g want %g\n", i, gd[i], wdx[i]); ok = false; }
        for (int i = 0; i < 4; i++) if (fabsf(gg[i] - wdg[i]) > 1e-3f) { printf("example: dg[%d] got %g want %g\n", i, gg[i], wdg[i]); ok = false; }
        for (int i = 0; i < 4; i++) if (fabsf(gb[i] - wdb[i]) > 1e-3f) { printf("example: db[%d] got %g want %g\n", i, gb[i], wdb[i]); ok = false; }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // tiny
    {
        int N = 1, C = 1;
        std::vector<float> x = {3.0f}, gamma = {1.0f}, mean = {3.0f}, rstd = {2.0f}, dy = {2.0f};
        if (!run_case(x, gamma, mean, rstd, dy, N, C, "1x1")) return 1;
    }
    // odd shapes
    {
        int N = 7, C = 61;
        std::vector<float> x((size_t)N * C), dy((size_t)N * C), gamma(C), mean(N), rstd(N);
        for (auto& v : x) v = xd(rng);
        for (auto& v : dy) v = dd(rng);
        for (auto& v : gamma) v = wd(rng);
        for (auto& v : mean) v = xd(rng) / 10;
        for (int q = 0; q < N; q++) rstd[q] = 0.1f + 0.1f * (float)((q % 5) + 1);
        if (!run_case(x, gamma, mean, rstd, dy, N, C, "7x61")) return 1;
    }
    // C = 16384 (2C smem over cap → dgonly + dbeta-stream fallback)
    {
        int N = 3, C = 16384;
        std::vector<float> x((size_t)N * C), dy((size_t)N * C), gamma(C), mean(N), rstd(N);
        for (auto& v : x) v = xd(rng);
        for (auto& v : dy) v = dd(rng);
        for (auto& v : gamma) v = wd(rng);
        for (int i = 0; i < N; i++) { mean[i] = xd(rng) / 10; rstd[i] = 0.05f + 0.05f * ((i % 3) + 1); }
        if (!run_case(x, gamma, mean, rstd, dy, N, C, "c16384")) return 1;
    }
    // perf shape
    {
        int N = 16384, C = 4096;
        std::vector<float> x((size_t)N * C), dy((size_t)N * C), gamma(C), mean(N), rstd(N);
        for (auto& v : x) v = xd(rng);
        for (auto& v : dy) v = dd(rng);
        for (auto& v : gamma) v = wd(rng);
        for (int i = 0; i < N; i++) { mean[i] = xd(rng) / 10; rstd[i] = 0.05f + 0.05f * ((i % 7) + 1); }
        if (!run_case(x, gamma, mean, rstd, dy, N, C, "perf-shape")) return 1;
    }
    printf("layer-norm-backward: all ok\n");
    return 0;
}
