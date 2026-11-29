// Edge-case tests: reduction (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include <algorithm>
#include "../../harness/specs/reduction.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "reduction: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // single element (sum = itself), all-negative, prime size
    {
        std::vector<float> in = {-3.5f};
        float* dI = cuda_malloc_f(1);
        float* dO = cuda_malloc_f(1);
        upload_f(dI, in);
        solve(dI, dO, 1);
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), dO, 4);
        if (std::fabs(got[0] + 3.5f) > 1e-5f) {
            fprintf(stderr, "reduction single: got %g\n", got[0]);
            fails++;
        }
        cuda_free_all();
    }
    {
        std::mt19937 rng(71);
        std::uniform_real_distribution<float> u(-10.f, 10.f);
        int n = 127;
        std::vector<float> in(n);
        for (auto& v : in) v = u(rng);
        float want = 0.0f;
        for (auto v : in) want += v;
        float* dI = cuda_malloc_f(n);
        float* dO = cuda_malloc_f(1);
        upload_f(dI, in);
        solve(dI, dO, n);
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), dO, 4);
        if (std::fabs(got[0] - want) > 1e-3f * std::fabs(want) + 1e-3f) {
            fprintf(stderr, "reduction prime127: got %g want %g\n", got[0], want);
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
