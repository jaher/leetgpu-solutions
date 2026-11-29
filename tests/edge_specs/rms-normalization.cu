// Edge-case tests: rms-normalization (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/rms-normalization.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "rms-normalization: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // all-zero row (rms=0, eps guards); single feature; prime size
    {
        // scalar gamma/beta, flat vector; all-zero input (rms = 0, eps
        // guards → out = beta everywhere); single element
        float gamma = 1.5f, beta = -0.25f, eps = 1e-5f;
        int N = 17;
        std::vector<float> in(N, 0.0f);
        std::vector<float> want(N, beta);
        float* dI = cuda_malloc_f(N);
        float* dO = cuda_malloc_f(N);
        upload_f(dI, in);
        solve(dI, gamma, beta, dO, N, eps);
        cuda_sync();
        std::vector<float> got(N);
        cuda_memcpy_d2h(got.data(), dO, N * sizeof(float));
        if (!allclose_f(got, want, 1e-6f, 1e-6f, detail)) {
            fprintf(stderr, "rmsnorm zero-input: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }
    {
        // single element: rms = sqrt(x²+eps)
        float gamma = 2.0f, beta = 0.0f, eps = 1e-5f;
        std::vector<float> in = {4.0f};
        float rms = std::sqrt(16.0f + eps);
        std::vector<float> want = {4.0f * gamma / rms};
        float* dI = cuda_malloc_f(1);
        float* dO = cuda_malloc_f(1);
        upload_f(dI, in);
        solve(dI, gamma, beta, dO, 1, eps);
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), dO, 4);
        if (!allclose_f(got, want, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "rmsnorm single: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
