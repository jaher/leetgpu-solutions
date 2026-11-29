// Spec: Sorting (hard)
// LeetGPU challenge 15: ascending fp32 sort, in-place, N up to 1M.
// Reference: std::sort with total order (bit-level comparison via the same
// transform — covers -0.0/+0.0 and the IEEE sign-magnitude subtleties).
// Exact match required (floats).
// Perf: N=1,000,000.
// Signature: solve(data, N)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>

extern "C" void solve(float* data, int n);

// IEEE-order comparator via the same bits transform the kernel uses
static uint32_t f2u(float f) {
    uint32_t b;
    memcpy(&b, &f, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
static bool ieee_less(float a, float b) { return f2u(a) < f2u(b); }

static bool run_case(std::vector<float> v, const char* tag) {
    int n = (int)v.size();
    int* d = cuda_malloc_i(n);
    cuda_memcpy_h2d(d, v.data(), (size_t)n * 4);
    solve((float*)d, n);
    cuda_sync();
    std::vector<float> got(n);
    cuda_memcpy_d2h(got.data(), d, (size_t)n * 4);
    std::sort(v.begin(), v.end(), ieee_less);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (int i = 0; i < n; i++) {
        if (got[i] != v[i]) {
            if (first == SIZE_MAX) first = i;
            bad++;
            float df = fabsf(got[i] - v[i]);
            if (df > worst) worst = df;
        }
    }
    bool ok = bad == 0;
    printf("%-14s N=%d: %s", tag, n, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0 : got[first],
                    first == SIZE_MAX ? 0 : v[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(15);

    // statement example
    {
        std::vector<float> v = {5.0f, 2.0f, 8.0f, 1.0f, 9.0f, 4.0f};
        if (!run_case(v, "example")) return 1;
    }
    // zeros: -0.0 before +0.0 (IEEE total order)
    {
        std::vector<float> v = {0.0f, -0.0f, 0.0f, -0.0f, 1.0f, -1.0f};
        if (!run_case(v, "zeros")) return 1;
    }
    // negatives spread across magnitudes
    {
        std::vector<float> v = {-1e30f, -1.0f, -0.001f, 0.0f, 0.001f, 1.0f, 1e30f,
                                -2.5f, 3.25f, -7.75f};
        if (!run_case(v, "negatives")) return 1;
    }
    // single element
    {
        std::vector<float> v = {42.5f};
        if (!run_case(v, "single")) return 1;
    }
    // sorted, reverse-sorted, all-equal
    {
        int n = 1024;
        std::vector<float> v(n);
        for (int i = 0; i < n; i++) v[i] = (float)i;
        if (!run_case(v, "sorted")) return 1;
        for (int i = 0; i < n; i++) v[i] = (float)(n - i);
        if (!run_case(v, "reverse")) return 1;
        std::vector<float> e(n, 3.14f);
        if (!run_case(e, "all-equal")) return 1;
    }
    // random 100k, mixed magnitudes
    {
        int n = 100000;
        std::vector<float> v(n);
        std::uniform_real_distribution<float> ud(-1000.0f, 1000.0f);
        for (auto& x : v) x = ud(rng);
        if (!run_case(v, "random-100k")) return 1;
    }
    // denormals and tiny values
    {
        std::vector<float> v = {1e-38f, -1e-38f, 1e-45f, -1e-45f, 0.0f, 1.0f, -1.0f,
                                1e-40f, -1e-40f};
        if (!run_case(v, "denormals")) return 1;
    }
    // perf shape N=1M
    {
        int n = 1000000;
        std::vector<float> v(n);
        std::uniform_real_distribution<float> ud(-1e6f, 1e6f);
        for (auto& x : v) x = ud(rng);
        if (!run_case(v, "perf-shape")) return 1;
    }
    printf("sorting: all ok\n");
    return 0;
}
