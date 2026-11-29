// Edge-case tests: value-clipping (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/value-clipping.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "value-clipping: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // values exactly at lo/hi boundaries must stay, outside must clip
    {
        float lo = -2.0f, hi = 3.0f;
        std::vector<float> in = {lo, hi, lo - 1.f, hi + 1.f, 0.f, -0.f};
        std::vector<float> want(in.size());
        for (size_t i = 0; i < in.size(); i++) want[i] = in[i] < lo ? lo : (in[i] > hi ? hi : in[i]);
        float* dI = cuda_malloc_f(in.size());
        float* dO = cuda_malloc_f(in.size());
        upload_f(dI, in);
        solve(dI, dO, lo, hi, (int)in.size());
        cuda_sync();
        std::vector<float> got(in.size());
        cuda_memcpy_d2h(got.data(), dO, in.size() * sizeof(float));
        if (!allclose_f(got, want, 0.f, 0.f, detail)) {
            fprintf(stderr, "clip boundaries: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
