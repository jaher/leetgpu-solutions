// Spec: Subarray Sum (medium)
// LeetGPU challenge 47: output[0] = sum input[S..E] inclusive, int32, exact.
// Perf: N=100M, S=17651, E=98765431.
// Signature: solve(const int* input, int* output, int N, int S, int E)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const int* input, int* output, int N, int S, int E);

static bool run_case(const std::vector<int>& h, int S, int E) {
    int N = (int)h.size();
    int* d_in = (int*)cuda_malloc_i(N);
    int* d_out = (int*)cuda_malloc_i(1);
    cuda_memcpy_h2d(d_in, h.data(), N * sizeof(int));
    int zero = 0;
    cuda_memcpy_h2d(d_out, &zero, 4);

    solve(d_in, d_out, N, S, E);
    cuda_sync();

    long long ref = 0;
    for (int i = S; i <= E; i++) ref += h[i];
    int got;
    cuda_memcpy_d2h(&got, d_out, 4);
    // values [1,11] over ~98M terms: max sum ~1.08e9 fits int32
    bool ok = ((long long)got == ref);
    if (!ok) fprintf(stderr, "subarray-sum N=%d S=%d E=%d: got %d want %lld\n", N, S, E, got, ref);
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case({1, 2, 3, 4, 5}, 1, 3)) return 1;   // 2+3+4=9
    if (!run_case({5}, 0, 0)) return 1;               // single element
    if (!run_case({1, 2, 3}, 0, 2)) return 1;         // full range
    if (!run_case({7, -1, -1, 7}, 1, 2)) return 1;    // negatives
    {
        std::mt19937 rng(47);
        std::uniform_int_distribution<int> d(1, 11);
        std::vector<int> h(100000000);
        for (auto& v : h) v = d(rng);
        if (!run_case(h, 17651, 98765431)) return 1;  // perf shape
    }
    return 0;
}
