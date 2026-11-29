// Edge-case tests: top-k-selection (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include <algorithm>
#include "../../harness/specs/top-k-selection.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "top-k-selection: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // k = 1; k = N (everything, sorted); ties
    {
        std::vector<float> in = {3.0f, -1.0f, 7.5f, 0.0f, 2.25f};
        std::vector<float> sorted = in;
        std::sort(sorted.begin(), sorted.end(), [](float a, float b) { return a > b; });
        int n = (int)in.size();
        for (int k : {1, n}) {
            float* dI = cuda_malloc_f(n);
            float* dO = cuda_malloc_f(k);
            upload_f(dI, in);
            solve(dI, dO, n, k);
            cuda_sync();
            std::vector<float> got(k);
            cuda_memcpy_d2h(got.data(), dO, k * sizeof(float));
            bool ok = true;
            for (int i = 0; i < k; i++)
                if (got[i] != sorted[i]) { ok = false; break; }
            if (!ok) {
                fprintf(stderr, "topk k=%d: mismatch\n", k);
                fails++;
            }
            cuda_free_all();
        }
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
