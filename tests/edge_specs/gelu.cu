// Edge-case tests: gelu (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/gelu.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "gelu: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // extremes + single element + prime size (host reference: 0.5f * in[i] * (1.0f + std::erf(in[i] * 0.70710678f)))
    {
        std::vector<float> in = {0.0f, -0.0f, 1e-38f, -1e-38f, 3.4e38f, -3.4e38f, -1.0f, 1.0f};
        std::vector<float> want(in.size());
        for (size_t i = 0; i < in.size(); i++) want[i] = (0.5f * in[i] * (1.0f + std::erf(in[i] * 0.70710678f)));
        float* dI = cuda_malloc_f(in.size());
        float* dO = cuda_malloc_f(in.size());
        upload_f(dI, in);
        solve(dI, dO, (int)in.size());
        cuda_sync();
        std::vector<float> got(in.size());
        cuda_memcpy_d2h(got.data(), dO, in.size() * sizeof(float));
        if (!allclose_f(got, want, 1e-6f, 1e-5f, detail)) {
            fprintf(stderr, "gelu edge extremes: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }
    {
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> u(-30.f, 30.f);
        int n = 101;
        std::vector<float> in(n), want(n);
        for (int i = 0; i < n; i++) { in[i] = u(rng); want[i] = (0.5f * in[i] * (1.0f + std::erf(in[i] * 0.70710678f))); }
        float* dI = cuda_malloc_f(n);
        float* dO = cuda_malloc_f(n);
        upload_f(dI, in);
        solve(dI, dO, n);
        cuda_sync();
        std::vector<float> got(n);
        cuda_memcpy_d2h(got.data(), dO, n * sizeof(float));
        if (!allclose_f(got, want, 1e-6f, 1e-5f, detail)) {
            fprintf(stderr, "gelu edge prime101: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
