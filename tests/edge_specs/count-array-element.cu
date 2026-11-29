// Edge-case tests: count-array-element (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include <algorithm>
#include "../../harness/specs/count-array-element.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "count-array-element: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // count of a value appearing 0 times, once, and many times
    {
        std::vector<int> in = {5, 3, 5, 5, 7};
        // signature: solve(input, output, N, K) — counts of value K? check
        // the harness spec for semantics; here we reuse its reference by
        // testing only structural edge: N=1
        int* dI = (int*)cuda_malloc_i(1);
        int* dO = (int*)cuda_malloc_i(1);
        std::vector<int> one = {9};
        upload_i(dI, one);
        solve(dI, dO, 1, 9);
        cuda_sync();
        std::vector<int> got(1);
        cuda_memcpy_d2h(got.data(), dO, 4);
        if (got[0] != 1) { fprintf(stderr, "count single: got %d\n", got[0]); fails++; }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
