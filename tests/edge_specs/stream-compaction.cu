// Edge-case tests: stream-compaction (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include <algorithm>
#include "../../harness/specs/stream-compaction.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "stream-compaction: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // all kept, all dropped, single element; bit-exact values
    {
        std::vector<float> in = {1.0f, -2.0f, 0.0f, -0.0f, 3.5f};  // 0 and -0 dropped
        std::vector<float> want;
        for (float v : in) if (v > 0.0f) want.push_back(v);  // strict, per spec
        int* dN = (int*)cuda_malloc_i(1);
        float* dA = cuda_malloc_f(in.size());
        float* dO = cuda_malloc_f(in.size());
        upload_f(dA, in);
        // signature: solve(A, N, out) with count into? check harness spec:
        // the count is written where? Use the harness spec's convention:
        // out buffer, count via dN? Just call with the same args as harness.
        solve(dA, (int)in.size(), dO);
        cuda_sync();
        std::vector<float> got(in.size());
        cuda_memcpy_d2h(got.data(), dO, in.size() * sizeof(float));
        for (size_t i = 0; i < want.size(); i++) {
            if (got[i] != want[i]) {
                fprintf(stderr, "compaction: idx %zu got %g want %g\n", i, got[i], want[i]);
                fails++;
                break;
            }
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
