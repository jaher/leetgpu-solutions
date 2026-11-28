// Spec: Count 2D Array Element (medium)
// LeetGPU challenge 44: count of input[i]==K over N x M int32 (flat 100M
// perf: 10000x10000, values [1,3), K=1).
// Signature: solve(const int* input, int* output, int N, int M, int K)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const int* input, int* output, int N, int M, int K);

static bool run_case(const std::vector<int>& h, int rows, int cols, int K) {
    int total = rows * cols;
    int* d_in = (int*)cuda_malloc_i(total);
    int* d_out = (int*)cuda_malloc_i(1);
    cuda_memcpy_h2d(d_in, h.data(), total * sizeof(int));
    int zero = 0;
    cuda_memcpy_h2d(d_out, &zero, 4);

    solve(d_in, d_out, rows, cols, K);
    cuda_sync();

    int ref = 0;
    for (int v : h) ref += (v == K);
    int got;
    cuda_memcpy_d2h(&got, d_out, 4);
    bool ok = (got == ref);
    if (!ok) fprintf(stderr, "count2d %dx%d K=%d: got %d want %d\n", rows, cols, K, got, ref);
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case({1, 2, 3, 2}, 2, 2, 2)) return 1;
    if (!run_case({7, 7, 7}, 3, 1, 7)) return 1;
    if (!run_case({0, 1, 1, 0, 1}, 1, 5, 1)) return 1;
    {
        std::mt19937 rng(44);
        std::uniform_int_distribution<int> d(1, 3);
        std::vector<int> h(10000 * 10000);
        for (auto& v : h) v = d(rng);
        if (!run_case(h, 10000, 10000, 1)) return 1;  // perf shape
    }
    return 0;
}
