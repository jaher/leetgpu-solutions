// Edge-case tests: prefix-sum (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include <algorithm>
#include "../../harness/specs/prefix-sum.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "prefix-sum: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // single element; all-negative (monotone decreasing); prime size
    {
        std::vector<float> in = {4.25f}, want = {4.25f};
        float* dI = cuda_malloc_f(1);
        float* dO = cuda_malloc_f(1);
        upload_f(dI, in);
        solve(dI, dO, 1);
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), dO, 4);
        if (got[0] != 4.25f) { fprintf(stderr, "prefix single: %g\n", got[0]); fails++; }
        cuda_free_all();
    }
    {
        std::mt19937 rng(91);
        std::uniform_real_distribution<float> u(-10.f, 10.f);
        int n = 127;
        std::vector<float> in(n), want(n);
        float acc = 0.0f;
        for (int i = 0; i < n; i++) { in[i] = u(rng); acc += in[i]; want[i] = acc; }
        float* dI = cuda_malloc_f(n);
        float* dO = cuda_malloc_f(n);
        upload_f(dI, in);
        solve(dI, dO, n);
        cuda_sync();
        std::vector<float> got(n);
        cuda_memcpy_d2h(got.data(), dO, n * sizeof(float));
        if (!allclose_f(got, want, 1e-3f, 1e-4f, detail)) {
            fprintf(stderr, "prefix prime127: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
