// Edge-case tests: 2d-max-pooling (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/2d-max-pooling.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "2d-max-pooling: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // 1x1 pooling window on a 2x2 image (identity); stride > window
    {
        // 1x1 kernel, stride 1, no padding → identity
        int N = 1, C = 1, H = 2, W = 2, pool = 1, stride = 1, padding = 0;
        std::vector<float> in = {1, 2, 3, 4};
        std::vector<float> want = {1, 2, 3, 4};
        float* dI = cuda_malloc_f(4);
        float* dO = cuda_malloc_f(4);
        upload_f(dI, in);
        solve(dI, dO, N, C, H, W, pool, stride, padding);
        cuda_sync();
        std::vector<float> got(4);
        cuda_memcpy_d2h(got.data(), dO, 16);
        if (!allclose_f(got, want, 0.f, 0.f, detail)) {
            fprintf(stderr, "pool 1x1 window: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
