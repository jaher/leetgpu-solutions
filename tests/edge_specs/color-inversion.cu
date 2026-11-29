// Edge-case tests: color-inversion (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/color-inversion.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "color-inversion: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // 1x1, odd width (RGB padding), max channel values
    {
        unsigned char img[3] = {0, 255, 128};
        unsigned char* dI;
        cudaMalloc(&dI, 3);
        cudaMemcpy(dI, img, 3, cudaMemcpyHostToDevice);
        solve(dI, 1, 1);
        cuda_sync();
        unsigned char got[3];
        cudaMemcpy(got, dI, 3, cudaMemcpyDeviceToHost);
        if (got[0] != 255 || got[1] != 0 || got[2] != 127) {
            fprintf(stderr, "inversion 1x1: got %d %d %d\n", got[0], got[1], got[2]);
            fails++;
        }
        cudaFree(dI);
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
