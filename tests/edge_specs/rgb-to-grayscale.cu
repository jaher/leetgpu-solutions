// Edge-case tests: rgb-to-grayscale (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/rgb-to-grayscale.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "rgb-to-grayscale: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // 1x1 image; known values (0.299/0.587/0.114 weights); odd width
    {
        // 1x1: R=255, G=0, B=0 -> 0.299*255 = 76.245
        std::vector<float> in = {255.f, 0.f, 0.f};
        float* dI = cuda_malloc_f(3);
        float* dO = cuda_malloc_f(1);
        upload_f(dI, in);
        solve(dI, dO, 1, 1);
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), dO, 4);
        if (std::fabs(got[0] - 76.245f) > 0.01f) {
            fprintf(stderr, "rgb2gray red: got %g want 76.245\n", got[0]);
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
