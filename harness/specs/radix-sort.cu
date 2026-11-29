// Spec: Radix sort (hard)
// LeetGPU challenge 36: sort uint32 ascending, N up to 100M (perf 50M).
// Reference: std::sort on host. Tolerance: exact (integer keys).
// Perf: N=50,000,000 (200 MB in/out).
// Signature: solve(input, output, N)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <cstdint>

extern "C" void solve(const uint32_t* input, uint32_t* output, int n);

static bool run_case(const std::vector<uint32_t>& in, const char* tag) {
    int n = (int)in.size();
    int* d_in = cuda_malloc_i(n);
    int* d_out = cuda_malloc_i(n);
    std::vector<int> g(n, -1);
    cuda_memcpy_h2d(d_out, g.data(), (size_t)n * 4);
    cuda_memcpy_h2d(d_in, in.data(), (size_t)n * 4);
    solve((const uint32_t*)d_in, (uint32_t*)d_out, n);
    cuda_sync();
    std::vector<uint32_t> got(n);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)n * 4);
    std::vector<uint32_t> ref(in);
    std::sort(ref.begin(), ref.end());
    int bad = 0; size_t first = SIZE_MAX; uint32_t worst = 0;
    for (int i = 0; i < n; i++) {
        if (got[i] != ref[i]) {
            if (first == SIZE_MAX) first = i;
            bad++;
            uint32_t df = got[i] > ref[i] ? got[i] - ref[i] : ref[i] - got[i];
            if (df > worst) worst = df;
        }
    }
    bool ok = bad == 0;
    printf("%-14s N=%d: %s", tag, n, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %u want %u worstdiff %u)", bad, first,
                    first == SIZE_MAX ? 0 : got[first],
                    first == SIZE_MAX ? 0 : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(36);

    // statement examples
    {
        std::vector<uint32_t> a = {170, 45, 75, 90, 2, 802, 24, 66};
        if (!run_case(a, "example1")) return 1;
        std::vector<uint32_t> b = {1, 4, 1, 3, 555, 1000, 2};
        if (!run_case(b, "example2")) return 1;
    }
    // extremes: 0 and UINT32_MAX, duplicated
    {
        std::vector<uint32_t> v = {0xFFFFFFFFu, 0, 0, 0xFFFFFFFFu, 0x80000000u, 1, 0x7FFFFFFFu};
        if (!run_case(v, "extremes")) return 1;
    }
    // single element
    {
        std::vector<uint32_t> v = {42};
        if (!run_case(v, "single")) return 1;
    }
    // exactly one chunk (4096) + 1: block-boundary
    {
        int n = 4097;
        std::vector<uint32_t> v(n);
        std::uniform_int_distribution<uint32_t> ud(0, 0xFFFFFFFFu);
        for (auto& x : v) x = ud(rng);
        if (!run_case(v, "chunk-bnd")) return 1;
    }
    // random 100k, full range
    {
        int n = 100000;
        std::vector<uint32_t> v(n);
        std::uniform_int_distribution<uint32_t> ud(0, 0xFFFFFFFFu);
        for (auto& x : v) x = ud(rng);
        if (!run_case(v, "random-100k")) return 1;
    }
    // clustered values (low entropy — many duplicates stress atomics)
    {
        int n = 100000;
        std::vector<uint32_t> v(n);
        std::uniform_int_distribution<uint32_t> ud(0, 255);
        for (auto& x : v) x = ud(rng);
        if (!run_case(v, "dups")) return 1;
    }
    // perf shape N=50M — reference std::sort ~5-10s; sample-verify + full-order check
    {
        int n = 50000000;
        std::vector<uint32_t> v(n);
        std::uniform_int_distribution<uint32_t> ud(0, 0xFFFFFFFFu);
        for (auto& x : v) x = ud(rng);
        int* d_in = cuda_malloc_i(n);
        int* d_out = cuda_malloc_i(n);
        cuda_memcpy_h2d(d_in, v.data(), (size_t)n * 4);
        solve((const uint32_t*)d_in, (uint32_t*)d_out, n);
        cuda_sync();
        // sort host copy in chunks: std::sort 50M ~ 4-6s, acceptable once
        std::vector<uint32_t> ref(v);
        std::sort(ref.begin(), ref.end());
        std::vector<uint32_t> got(n);
        cuda_memcpy_d2h(got.data(), d_out, (size_t)n * 4);
        int bad = 0; size_t first = SIZE_MAX;
        for (int i = 0; i < n; i++)
            if (got[i] != ref[i]) { if (first == SIZE_MAX) first = i; bad++; }
        bool ok = bad == 0;
        printf("%-14s N=%d: %s", "perf-shape", n, ok ? "ok" : "FAIL");
        if (!ok) printf(" (bad=%d first=[%zu] got %u want %u)", bad, first,
                        first == SIZE_MAX ? 0 : got[first],
                        first == SIZE_MAX ? 0 : ref[first]);
        printf("\n");
        cuda_free_all();
        if (!ok) return 1;
    }
    printf("radix-sort: all ok\n");
    return 0;
}
