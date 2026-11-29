// Edge-case tests: jacobi-stencil-2d (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/jacobi-stencil-2d.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "jacobi-stencil-2d: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // 1x1 interior (all boundary -> unchanged); interior equals boundary avg
    {
        // 3x3 grid: interior is the average of its 4 neighbors
        std::vector<float> in = {1, 2, 3, 4, 100, 6, 7, 8, 9};
        std::vector<float> want = in;
        want[4] = (in[1] + in[3] + in[5] + in[7]) / 4.0f;
        float* dI = cuda_malloc_f(9);
        float* dO = cuda_malloc_f(9);
        upload_f(dI, in);
        solve(dI, dO, 3, 3);
        cuda_sync();
        std::vector<float> got(9);
        cuda_memcpy_d2h(got.data(), dO, 36);
        if (!allclose_f(got, want, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "jacobi 3x3: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
