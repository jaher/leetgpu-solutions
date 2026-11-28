// Spec: Histogramming (medium)
// LeetGPU challenge 13: histogram of int32 values into num_bins bins;
// values outside [0, num_bins) are ignored. Buffer pre-zeroed (platform
// convention, matches histogram.zero_() in the reference). Exact equality.
// Perf: N=50M, num_bins=256.
// Signature: solve(const int* input, int* histogram, int N, int num_bins)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const int* input, int* histogram, int N, int num_bins);

static bool run_case(const std::vector<int>& h, int num_bins, unsigned seed) {
    int N = (int)h.size();
    int* d_in = (int*)cuda_malloc_i(N);
    int* d_hist = (int*)cuda_malloc_i(num_bins);
    cuda_memcpy_h2d(d_in, h.data(), N * sizeof(int));
    std::vector<int> zeros(num_bins, 0);
    cuda_memcpy_h2d(d_hist, zeros.data(), num_bins * sizeof(int));

    solve(d_in, d_hist, N, num_bins);
    cuda_sync();

    std::vector<int> ref(num_bins, 0);
    for (int v : h)
        if (v >= 0 && v < num_bins) ref[v]++;

    std::vector<int> got(num_bins);
    cuda_memcpy_d2h(got.data(), d_hist, num_bins * sizeof(int));
    bool ok = true;
    for (int i = 0; i < num_bins; i++) {
        if (got[i] != ref[i]) {
            char buf[256];
            snprintf(buf, sizeof(buf), "bin %d: got %d, want %d", i, got[i], ref[i]);
            fprintf(stderr, "histogramming N=%d bins=%d: %s\n", N, num_bins, buf);
            ok = false;
            break;
        }
    }
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(42);
    // small exact cases
    if (!run_case({0, 1, 2, 3}, 4, 1)) return 1;                 // identity
    if (!run_case({5, 5, 5, 5}, 10, 2)) return 1;                // all same
    if (!run_case({-1, 0, 10, 3}, 3, 3)) return 1;               // out-of-range
    if (!run_case({0}, 1, 4)) return 1;                          // single bin
    // random moderate
    {
        std::uniform_int_distribution<int> d(-5, 300);
        std::vector<int> h(10000);
        for (auto& v : h) v = d(rng);
        if (!run_case(h, 256, 5)) return 1;
    }
    // perf shape
    {
        std::uniform_int_distribution<int> d(0, 255);
        std::vector<int> h(50000000);
        for (auto& v : h) v = d(rng);
        if (!run_case(h, 256, 6)) return 1;
    }
    return 0;
}
