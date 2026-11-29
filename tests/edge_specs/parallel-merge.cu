// Edge-case tests: parallel-merge (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include <algorithm>
#include "../../harness/specs/parallel-merge.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "parallel-merge: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // empty B, single elements, duplicate values
    {
        std::vector<float> a = {1.0f, 3.0f, 5.0f};
        std::vector<float> b = {};
        std::vector<float> want = a;
        float* dA = cuda_malloc_f(3); float* dB = cuda_malloc_f(1); float* dC = cuda_malloc_f(3);
        upload_f(dA, a); upload_f(dB, b);
        solve(dA, dB, dC, 3, 0);
        cuda_sync();
        std::vector<float> got(3);
        cuda_memcpy_d2h(got.data(), dC, 12);
        if (!allclose_f(got, want, 0.f, 0.f, detail)) {
            fprintf(stderr, "merge empty B: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }
    {
        std::vector<float> a = {2.0f, 2.0f, 4.0f};
        std::vector<float> b = {2.0f, 4.0f, 4.0f};
        std::vector<float> want(6);
        std::merge(a.begin(), a.end(), b.begin(), b.end(), want.begin());
        float* dA = cuda_malloc_f(3); float* dB = cuda_malloc_f(3); float* dC = cuda_malloc_f(6);
        upload_f(dA, a); upload_f(dB, b);
        solve(dA, dB, dC, 3, 3);
        cuda_sync();
        std::vector<float> got(6);
        cuda_memcpy_d2h(got.data(), dC, 24);
        if (!allclose_f(got, want, 0.f, 0.f, detail)) {
            fprintf(stderr, "merge duplicates: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
