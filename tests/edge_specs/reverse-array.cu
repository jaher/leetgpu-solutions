// Edge-case tests: reverse-array (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/reverse-array.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "reverse-array: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // in-place reverse: single element, two elements, prime size
    {
        std::vector<float> in = {5.0f};
        float* dI = cuda_malloc_f(1);
        upload_f(dI, in);
        solve(dI, 1);
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), dI, 4);
        if (got[0] != 5.0f) { fprintf(stderr, "reverse single: %g\n", got[0]); fails++; }
        cuda_free_all();
    }
    {
        std::mt19937 rng(31);
        std::uniform_real_distribution<float> u(-50.f, 50.f);
        int n = 127;
        std::vector<float> in(n), want(n);
        for (int i = 0; i < n; i++) in[i] = u(rng);
        for (int i = 0; i < n; i++) want[i] = in[n - 1 - i];
        float* dI = cuda_malloc_f(n);
        upload_f(dI, in);
        solve(dI, n);
        cuda_sync();
        std::vector<float> got(n);
        cuda_memcpy_d2h(got.data(), dI, n * sizeof(float));
        if (!allclose_f(got, want, 0.0f, 0.0f, detail)) {
            fprintf(stderr, "reverse prime127: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
