// Spec: Integral Image (medium)
// LeetGPU challenge 77: summed area table over H x W fp32, row-major.
// output[i][j] = sum of input[0..i][0..j]. Exact float comparison would drift for
// large tables (reference accumulates row-then-column too, but ordering may differ);
// tolerance scaled with table size.
// Perf: H=W=8192 (256 MB).
// Signature: solve(input, output, H, W)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* input, float* output, int H, int W);

static bool run_case(const std::vector<float>& h, int H, int W, const char* tag) {
    int* d_in = (int*)cuda_malloc_f((size_t)H * W);
    int* d_out = (int*)cuda_malloc_f((size_t)H * W);
    cuda_memcpy_h2d(d_in, h.data(), (size_t)H * W * 4);

    solve((float*)d_in, (float*)d_out, H, W);
    cuda_sync();

    // reference: row scan then column scan (same order as the kernel; compare with
    // tolerance since accumulation orders can still differ)
    std::vector<float> ref((size_t)H * W);
    for (int i = 0; i < H; i++) {
        float run = 0.0f;
        for (int j = 0; j < W; j++) {
            run += h[(size_t)i * W + j];
            ref[(size_t)i * W + j] = run;
        }
    }
    for (int j = 0; j < W; j++) {
        float run = 0.0f;
        for (int i = 0; i < H; i++) {
            run += ref[(size_t)i * W + j];
            ref[(size_t)i * W + j] = run;
        }
    }

    std::vector<float> got((size_t)H * W);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)H * W * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    float tol = 1e-3f * (H > W ? H : W);   // sums up to 16384*16384*100 ≈ 2.7e10
    for (size_t i = 0; i < ref.size(); i++) {
        float d = fabsf(got[i] - ref[i]);
        float t = tol * (1.0f + fabsf(ref[i]) * 1e-6f);
        if (d > t) { if (first == SIZE_MAX) first = i; bad++; if (d > worst) worst = d; }
    }
    bool ok = bad == 0;
    printf("%-12s H=%d W=%d: %s", tag, H, W, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first], first == SIZE_MAX ? 0.f : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(13);
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);

    // statement example: 3x3 exact
    {
        std::vector<float> in = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        std::vector<float> want = {1, 3, 6, 5, 12, 21, 12, 27, 45};
        int* d_in = (int*)cuda_malloc_f(9);
        int* d_out = (int*)cuda_malloc_f(9);
        cuda_memcpy_h2d(d_in, in.data(), 36);
        solve((float*)d_in, (float*)d_out, 3, 3);
        cuda_sync();
        std::vector<float> got(9);
        cuda_memcpy_d2h(got.data(), d_out, 36);
        bool ok = true;
        for (int i = 0; i < 9; i++)
            if (fabsf(got[i] - want[i]) > 1e-4f) { printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false; }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }

    // 1x1, 1xN, Nx1
    if (!run_case({42.0f}, 1, 1, "1x1")) return 1;
    {
        std::vector<float> r(7); for (auto& x : r) x = dist(rng);
        if (!run_case(r, 1, 7, "1x7")) return 1;
        if (!run_case(r, 7, 1, "7x1")) return 1;
    }
    // odd sizes + W > threads*chunk boundary
    {
        std::vector<float> m((size_t)5 * 257); for (auto& x : m) x = dist(rng);
        if (!run_case(m, 5, 257, "5x257")) return 1;
        std::vector<float> m2((size_t)257 * 3); for (auto& x : m2) x = dist(rng);
        if (!run_case(m2, 257, 3, "257x3")) return 1;
    }
    // moderate random
    {
        std::vector<float> m((size_t)64 * 64); for (auto& x : m) x = dist(rng);
        if (!run_case(m, 64, 64, "64x64")) return 1;
    }
    // perf shape
    {
        std::vector<float> m((size_t)8192 * 8192); for (auto& x : m) x = dist(rng);
        if (!run_case(m, 8192, 8192, "perf-8k")) return 1;
    }
    printf("integral-image: all ok\n");
    return 0;
}
