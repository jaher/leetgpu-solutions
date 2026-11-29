// Edge-case tests: relu (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/relu.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "relu: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // extremes: denormals, +-FLT_MAX, exact zero (both signs)
    {
        std::vector<float> in = {0.0f, -0.0f, 1e-38f, -1e-38f, 3.4e38f, -3.4e38f, 1.175494e-38f};
        float* dI = cuda_malloc_f(in.size());
        float* dO = cuda_malloc_f(in.size());
        upload_f(dI, in);
        solve(dI, dO, (int)in.size());
        cuda_sync();
        std::vector<float> got(in.size());
        cuda_memcpy_d2h(got.data(), dO, in.size() * sizeof(float));
        std::vector<float> want(in.size());
        for (size_t i = 0; i < in.size(); i++) want[i] = in[i] > 0.0f ? in[i] : 0.0f;
        if (!allclose_f(got, want, 0.0f, 0.0f, detail)) {
            fprintf(stderr, "relu edge extremes: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }
    // single element
    {
        std::vector<float> in = {-7.25f};
        float* dI = cuda_malloc_f(1);
        float* dO = cuda_malloc_f(1);
        upload_f(dI, in);
        solve(dI, dO, 1);
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), dO, 4);
        if (!(got[0] == 0.0f)) { fprintf(stderr, "relu edge single: got %g\n", got[0]); fails++; }
        cuda_free_all();
    }
    // prime size with mixed signs
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> u(-1e30f, 1e30f);
        std::vector<float> in(101);
        for (auto& v : in) v = u(rng);
        float* dI = cuda_malloc_f(in.size());
        float* dO = cuda_malloc_f(in.size());
        upload_f(dI, in);
        solve(dI, dO, (int)in.size());
        cuda_sync();
        std::vector<float> got(in.size());
        cuda_memcpy_d2h(got.data(), dO, in.size() * sizeof(float));
        std::vector<float> want(in.size());
        for (size_t i = 0; i < in.size(); i++) want[i] = in[i] > 0.0f ? in[i] : 0.0f;
        if (!allclose_f(got, want, 0.0f, 0.0f, detail)) {
            fprintf(stderr, "relu edge prime101: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
