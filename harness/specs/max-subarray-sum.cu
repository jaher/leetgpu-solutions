// Spec: Max Subarray Sum (medium)
// LeetGPU challenge 51: max sum of any contiguous window of EXACTLY
// window_size elements, int32. Perf: N=50000, W=25000, values [-10, 11).
// Signature: solve(const int* input, int* output, int N, int window_size)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const int* input, int* output, int N, int window_size);

static bool run_case(const std::vector<int>& h, int W) {
    int N = (int)h.size();
    int* d_in = (int*)cuda_malloc_i(N);
    int* d_out = (int*)cuda_malloc_i(1);
    cuda_memcpy_h2d(d_in, h.data(), N * sizeof(int));
    int zero = 0;
    cuda_memcpy_h2d(d_out, &zero, 4);

    solve(d_in, d_out, N, W);
    cuda_sync();

    // reference: sliding window
    long long cur = 0;
    for (int i = 0; i < W; i++) cur += h[i];
    long long best = cur;
    for (int i = W; i < N; i++) {
        cur += h[i] - h[i - W];
        if (cur > best) best = cur;
    }
    int got;
    cuda_memcpy_d2h(&got, d_out, 4);
    bool ok = (got == (int)best);
    if (!ok) fprintf(stderr, "max-subarray N=%d W=%d: got %d want %d\n", N, W, got, (int)best);
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case({1, 2, 3, 4, 5}, 2)) return 1;      // best 4+5=9
    if (!run_case({5, -1, -1, -1, 5}, 2)) return 1;   // all windows negative except ends
    if (!run_case({3}, 1)) return 1;                  // W=N
    if (!run_case({-5, -3, -8}, 2)) return 1;         // all-negative windows
    if (!run_case({2, 2, 2, 2}, 4)) return 1;
    {
        std::mt19937 rng(51);
        std::uniform_int_distribution<int> d(-10, 11);
        std::vector<int> h(50000);
        for (auto& v : h) v = d(rng);
        if (!run_case(h, 25000)) return 1;  // perf shape
    }
    return 0;
}
