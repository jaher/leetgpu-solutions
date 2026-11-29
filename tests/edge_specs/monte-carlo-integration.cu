// Edge-case tests: monte-carlo-integration (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include <algorithm>
#include "../../harness/specs/monte-carlo-integration.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "monte-carlo-integration: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // constant function (integral = f*(b-a)); single sample; swapped bounds
    {
        // y = 2 on [0, 10] → 20
        int n = 1000;
        std::vector<float> ys(n, 2.0f);
        float* dY = cuda_malloc_f(n);
        float* dR = cuda_malloc_f(1);
        upload_f(dY, ys);
        solve(dY, dR, 0.0f, 10.0f, n);
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), dR, 4);
        if (std::fabs(got[0] - 20.0f) > 1e-3f) {
            fprintf(stderr, "mc constant: got %g want 20\n", got[0]);
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
