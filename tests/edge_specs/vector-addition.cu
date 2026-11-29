// Edge-case tests: vector-addition (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/vector-addition.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "vector-addition: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // A + B with extreme magnitudes and cancellation
    {
        std::vector<float> a = {3.4e38f, -3.4e38f, 0.0f, 1e-38f};
        std::vector<float> b = {1.0f, 1.0f, -0.0f, -1e-38f};
        std::vector<float> want(a.size());
        for (size_t i = 0; i < a.size(); i++) want[i] = a[i] + b[i];
        float* dA = cuda_malloc_f(a.size());
        float* dB = cuda_malloc_f(b.size());
        float* dC = cuda_malloc_f(a.size());
        upload_f(dA, a); upload_f(dB, b);
        solve(dA, dB, dC, (int)a.size());
        cuda_sync();
        std::vector<float> got(a.size());
        cuda_memcpy_d2h(got.data(), dC, a.size() * sizeof(float));
        // inf expected for the first pair: compare bit-exactly
        if (!bits_equal_f(got.data(), want.data(), a.size())) {
            fprintf(stderr, "vecadd edge extremes: mismatch (want %g %g %g %g)\n",
                    want[0], want[1], want[2], want[3]);
            fails++;
        }
        cuda_free_all();
    }
    // single element
    {
        float* dA = cuda_malloc_f(1); float* dB = cuda_malloc_f(1); float* dC = cuda_malloc_f(1);
        std::vector<float> a = {2.5f}, b = {-4.0f};
        upload_f(dA, a); upload_f(dB, b);
        solve(dA, dB, dC, 1);
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), dC, 4);
        if (got[0] != -1.5f) { fprintf(stderr, "vecadd edge single: %g\n", got[0]); fails++; }
        cuda_free_all();
    }
    // prime size
    {
        std::mt19937 rng(3);
        std::uniform_real_distribution<float> u(-1000.f, 1000.f);
        int n = 127;
        std::vector<float> a(n), b(n), want(n);
        for (int i = 0; i < n; i++) { a[i] = u(rng); b[i] = u(rng); want[i] = a[i] + b[i]; }
        float* dA = cuda_malloc_f(n); float* dB = cuda_malloc_f(n); float* dC = cuda_malloc_f(n);
        upload_f(dA, a); upload_f(dB, b);
        solve(dA, dB, dC, n);
        cuda_sync();
        std::vector<float> got(n);
        cuda_memcpy_d2h(got.data(), dC, n * sizeof(float));
        if (!allclose_f(got, want, 1e-3f, 1e-5f, detail)) {
            fprintf(stderr, "vecadd edge prime127: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
