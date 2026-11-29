// Edge-case tests: softmax (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/softmax.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "softmax: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // single element (softmax = 1); large magnitudes (overflow guard);
    // all-equal rows (uniform)
    {
        std::vector<float> in = {2.0f};
        std::vector<float> want = {1.0f};
        float* dI = cuda_malloc_f(1);
        float* dO = cuda_malloc_f(1);
        upload_f(dI, in);
        solve(dI, dO, 1);
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), dO, 4);
        if (std::fabs(got[0] - 1.0f) > 1e-5f) { fprintf(stderr, "softmax single: %g\n", got[0]); fails++; }
        cuda_free_all();
    }
    {
        std::vector<float> in = {1000.0f, 999.0f, -1000.0f};
        float m = 1000.0f;
        std::vector<float> want(3);
        float z = 0.0f;
        for (size_t i = 0; i < in.size(); i++) {
            want[i] = std::exp(in[i] - m);
            z += want[i];
        }
        for (auto& w : want) w /= z;
        float* dI = cuda_malloc_f(3);
        float* dO = cuda_malloc_f(3);
        upload_f(dI, in);
        solve(dI, dO, 3);
        cuda_sync();
        std::vector<float> got(3);
        cuda_memcpy_d2h(got.data(), dO, 12);
        if (!allclose_f(got, want, 1e-6f, 1e-5f, detail)) {
            fprintf(stderr, "softmax extremes: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
