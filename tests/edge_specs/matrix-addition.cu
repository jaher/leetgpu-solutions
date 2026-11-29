// Edge-case tests: matrix-addition (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/matrix-addition.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "matrix-addition: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // cancellation, single element, prime dims
    {
        std::vector<float> a = {3.4e38f, -3.4e38f, 1.0f};
        std::vector<float> b = {1.0f, 1.0f, -1.0f};
        std::vector<float> want(3);
        for (size_t i = 0; i < 3; i++) want[i] = a[i] + b[i];
        float* dA = cuda_malloc_f(3); float* dB = cuda_malloc_f(3); float* dC = cuda_malloc_f(3);
        upload_f(dA, a); upload_f(dB, b);
        solve(dA, dB, dC, 3);
        cuda_sync();
        std::vector<float> got(3);
        cuda_memcpy_d2h(got.data(), dC, 12);
        if (!bits_equal_f(got.data(), want.data(), 3)) {
            fprintf(stderr, "matadd extremes: mismatch\n");
            fails++;
        }
        cuda_free_all();
    }
    {
        std::mt19937 rng(51);
        std::uniform_real_distribution<float> u(-1e6f, 1e6f);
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
            fprintf(stderr, "matadd prime127: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
