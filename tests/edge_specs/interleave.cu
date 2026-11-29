// Edge-case tests: interleave (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/interleave.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "interleave: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // single element each, prime size, exact pattern check
    {
        std::vector<float> a = {1.0f};
        std::vector<float> b = {2.0f};
        std::vector<float> want = {1.0f, 2.0f};
        float* dA = cuda_malloc_f(1); float* dB = cuda_malloc_f(1); float* dO = cuda_malloc_f(2);
        upload_f(dA, a); upload_f(dB, b);
        solve(dA, dB, dO, 1);
        cuda_sync();
        std::vector<float> got(2);
        cuda_memcpy_d2h(got.data(), dO, 8);
        if (!allclose_f(got, want, 0.f, 0.f, detail)) {
            fprintf(stderr, "interleave single: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }
    {
        int n = 63;
        std::vector<float> a(n), b(n), want(2 * n);
        for (int i = 0; i < n; i++) { a[i] = (float)i; b[i] = (float)(-i); }
        for (int i = 0; i < n; i++) { want[2 * i] = a[i]; want[2 * i + 1] = b[i]; }
        float* dA = cuda_malloc_f(n); float* dB = cuda_malloc_f(n); float* dO = cuda_malloc_f(2 * n);
        upload_f(dA, a); upload_f(dB, b);
        solve(dA, dB, dO, n);
        cuda_sync();
        std::vector<float> got(2 * n);
        cuda_memcpy_d2h(got.data(), dO, 2 * n * sizeof(float));
        if (!allclose_f(got, want, 0.f, 0.f, detail)) {
            fprintf(stderr, "interleave 63: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
