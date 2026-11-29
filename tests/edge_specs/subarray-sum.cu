// Edge-case tests: subarray-sum (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include <algorithm>
#include "../../harness/specs/subarray-sum.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "subarray-sum: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // full-range subarray; single-element range
    {
        std::mt19937 rng(111);
        std::uniform_int_distribution<int> u(-100, 100);
        int n = 33;
        std::vector<int> in(n);
        for (auto& v : in) v = u(rng);
        // full range [0, n-1] and a single element [5,5]
        for (auto se : {std::pair<int,int>(0, n - 1), {5, 5}}) {
            int s = se.first, e = se.second;
            int want = 0;
            for (int i = s; i <= e; i++) want += in[i];
            int* dI = (int*)cuda_malloc_i(n);
            int* dO = (int*)cuda_malloc_i(1);
            upload_i(dI, in);
            solve(dI, dO, n, s, e);
            cuda_sync();
            std::vector<int> got(1);
            cuda_memcpy_d2h(got.data(), dO, 4);
            if (got[0] != want) {
                fprintf(stderr, "subarray s=%d e=%d: got %d want %d\n", s, e, got[0], want);
                fails++;
            }
            cuda_free_all();
        }
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
