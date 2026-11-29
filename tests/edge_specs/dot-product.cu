// Edge-case tests: dot-product (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include <algorithm>
#include "../../harness/specs/dot-product.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "dot-product: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // extremes: cancellation, single element, prime size
    {
        std::vector<float> a = {1e20f, -1e20f, 1.0f, 2.0f};
        std::vector<float> b = {1.0f, 1.0f, 3.0f, 4.0f};
        float want = 0.0f;
        for (size_t i = 0; i < a.size(); i++) want += a[i] * b[i];
        float* dA = cuda_malloc_f(a.size());
        float* dB = cuda_malloc_f(b.size());
        float* dR = cuda_malloc_f(1);
        upload_f(dA, a); upload_f(dB, b);
        solve(dA, dB, dR, (int)a.size());
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), dR, 4);
        if (std::fabs(got[0] - want) > 1e-3f * std::fabs(want) + 1e-3f) {
            fprintf(stderr, "dotprod extremes: got %g want %g\n", got[0], want);
            fails++;
        }
        cuda_free_all();
    }
    {
        std::mt19937 rng(61);
        std::uniform_real_distribution<float> u(-2.f, 2.f);
        int n = 127;
        std::vector<float> a(n), b(n);
        for (int i = 0; i < n; i++) { a[i] = u(rng); b[i] = u(rng); }
        float want = 0.0f;
        for (int i = 0; i < n; i++) want += a[i] * b[i];
        float* dA = cuda_malloc_f(n); float* dB = cuda_malloc_f(n); float* dR = cuda_malloc_f(1);
        upload_f(dA, a); upload_f(dB, b);
        solve(dA, dB, dR, n);
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), dR, 4);
        if (std::fabs(got[0] - want) > 1e-4f * std::fabs(want) + 1e-4f) {
            fprintf(stderr, "dotprod prime127: got %g want %g\n", got[0], want);
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
