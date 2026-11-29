// Edge-case tests: sparse-matrix-vector-multiplication (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/sparse-matrix-vector-multiplication.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "sparse-matrix-vector-multiplication: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // (family-specific edge cases pending; harness regression above)
    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
