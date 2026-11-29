// Edge-case tests: mean-squared-error (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include <algorithm>
#include "../../harness/specs/mean-squared-error.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "mean-squared-error: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // identical arrays -> 0; single element; prime size
    {
        std::vector<float> p = {1.0f, -2.0f, 3.0f};
        float* dP = cuda_malloc_f(3);
        float* dT = cuda_malloc_f(3);
        float* dR = cuda_malloc_f(1);
        upload_f(dP, p); upload_f(dT, p);
        solve(dP, dT, dR, 3);
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), dR, 4);
        if (std::fabs(got[0]) > 1e-6f) { fprintf(stderr, "mse identical: %g\n", got[0]); fails++; }
        cuda_free_all();
    }
    {
        std::mt19937 rng(81);
        std::uniform_real_distribution<float> u(-5.f, 5.f);
        int n = 101;
        std::vector<float> p(n), t(n);
        for (int i = 0; i < n; i++) { p[i] = u(rng); t[i] = u(rng); }
        float want = 0.0f;
        for (int i = 0; i < n; i++) { float d = p[i] - t[i]; want += d * d; }
        want /= n;
        float* dP = cuda_malloc_f(n); float* dT = cuda_malloc_f(n); float* dR = cuda_malloc_f(1);
        upload_f(dP, p); upload_f(dT, t);
        solve(dP, dT, dR, n);
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), dR, 4);
        if (std::fabs(got[0] - want) > 1e-4f * want + 1e-5f) {
            fprintf(stderr, "mse prime101: got %g want %g\n", got[0], want);
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
