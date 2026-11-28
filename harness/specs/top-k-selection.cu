// Spec: Top K Selection (medium)
// LeetGPU challenge 29: k largest values in DESCENDING order; atol 1e-5, rtol 0.
// Perf: N=50M, k=100, values in [-1e6, 1e6].
// Signature: solve(const float* input, float* output, int N, int k)
#include "../spec.h"
#include <cstdio>
#include <algorithm>
#include <functional>
#include <string>

extern "C" void solve(const float* input, float* output, int N, int k);

static bool run_case(const std::vector<float>& h, int k, unsigned seed) {
    int N = (int)h.size();
    float* in = cuda_malloc_f(N);
    float* out = cuda_malloc_f(k ? k : 1);
    upload_f(in, h);

    solve(in, out, N, k);
    cuda_sync();

    // reference: sort descending, take first k (stable w.r.t. value)
    std::vector<float> sorted = h;
    std::sort(sorted.begin(), sorted.end(), std::greater<float>());

    std::string detail;
    bool ok = true;
    if (k > 0) {
        ok = compare_f(out, sorted.data(), k, 1e-5f, 0.0f, detail);
        // also verify descending order explicitly
        if (ok) {
            std::vector<float> got;
            download_f(out, k, got);
            for (int i = 1; i < k; i++) {
                if (got[i - 1] < got[i] - 1e-6f) {
                    char buf[256];
                    snprintf(buf, sizeof(buf), "not descending at [%d]: %g < %g", i, got[i - 1],
                             got[i]);
                    detail = buf;
                    ok = false;
                    break;
                }
            }
        }
    }
    if (!ok) fprintf(stderr, "top-k N=%d k=%d: %s\n", N, k, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case({1.0f, 5.0f, 3.0f, 2.0f, 4.0f}, 3, 0)) return 1;
    if (!run_case({7.0f, 7.0f, 7.0f, 7.0f}, 2, 0)) return 1;   // duplicates
    if (!run_case({42.0f}, 1, 0)) return 1;                     // single element
    if (!run_case({5.0f, 4.0f, 3.0f, 2.0f, 1.0f}, 5, 0)) return 1;
    if (!run_case({-1.0f, -2.0f, -3.0f}, 2, 0)) return 1;       // negatives

    // random cases incl. perf shapes
    struct Case { int N, k; unsigned seed; };
    const Case cases[] = {
        {1000, 10, 1}, {1048576, 100, 2}, {10000019, 100, 3}, {4194304, 100, 4},
        {50000000, 100, 5},
    };
    for (const Case& c : cases) {
        std::vector<float> h(c.N);
        // values in [-1e6, 1e6] like the perf test
        unsigned s = c.seed;
        for (int i = 0; i < c.N; i++) {
            s = s * 1664525u + 1013904223u;
            float u = (float)((s >> 8) & 0xFFFFFF) / 16777216.0f;
            h[i] = -1e6f + 2e6f * u;
        }
        if (!run_case(h, c.k, c.seed)) return 1;
    }
    return 0;
}
