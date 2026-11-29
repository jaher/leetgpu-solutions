// Edge-case tests: histogramming (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include <algorithm>
#include "../../harness/specs/histogramming.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "histogramming: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // single bin value repeated; values at bin edges; prime count
    {
        int bins = 8;
        std::vector<int> in = {0, 7, 0, 7, 0, 7};
        std::vector<int> want(bins, 0);
        for (int v : in) want[v]++;
        int* dI = (int*)cuda_malloc_i(in.size());
        int* dH = (int*)cuda_malloc_i(bins);
        upload_i(dI, in);
        solve(dI, dH, (int)in.size(), bins);
        cuda_sync();
        std::vector<int> got(bins);
        cuda_memcpy_d2h(got.data(), dH, bins * sizeof(int));
        for (int b = 0; b < bins; b++) {
            if (got[b] != want[b]) {
                fprintf(stderr, "hist edges: bin %d got %d want %d\n", b, got[b], want[b]);
                fails++;
                break;
            }
        }
        cuda_free_all();
    }
    {
        std::mt19937 rng(101);
        std::uniform_int_distribution<int> u(0, 15);
        int n = 1009, bins = 16;
        std::vector<int> in(n), want(bins, 0);
        for (auto& v : in) { v = u(rng); want[v]++; }
        int* dI = (int*)cuda_malloc_i(n);
        int* dH = (int*)cuda_malloc_i(bins);
        upload_i(dI, in);
        solve(dI, dH, n, bins);
        cuda_sync();
        std::vector<int> got(bins);
        cuda_memcpy_d2h(got.data(), dH, bins * sizeof(int));
        for (int b = 0; b < bins; b++) {
            if (got[b] != want[b]) {
                fprintf(stderr, "hist prime1009: bin %d got %d want %d\n", b, got[b], want[b]);
                fails++;
                break;
            }
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
