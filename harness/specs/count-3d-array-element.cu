// Spec: Count 3D Array Element (medium)
// LeetGPU challenge 45: count of input==P over N x M x K int32 (perf
// 500^3, values [1,3), P=2).
// Signature: solve(const int* input, int* output, int N, int M, int K, int P)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const int* input, int* output, int N, int M, int K, int P);

static bool run_case(const std::vector<int>& h, int n, int m, int k, int P) {
    int total = n * m * k;
    int* d_in = (int*)cuda_malloc_i(total);
    int* d_out = (int*)cuda_malloc_i(1);
    cuda_memcpy_h2d(d_in, h.data(), total * sizeof(int));
    int zero = 0;
    cuda_memcpy_h2d(d_out, &zero, 4);

    solve(d_in, d_out, n, m, k, P);
    cuda_sync();

    int ref = 0;
    for (int v : h) ref += (v == P);
    int got;
    cuda_memcpy_d2h(&got, d_out, 4);
    bool ok = (got == ref);
    if (!ok) fprintf(stderr, "count3d %dx%dx%d P=%d: got %d want %d\n", n, m, k, P, got, ref);
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case({1, 2, 3, 4, 2, 2}, 1, 2, 3, 2)) return 1;
    if (!run_case({9, 9}, 2, 1, 1, 9)) return 1;
    {
        std::mt19937 rng(45);
        std::uniform_int_distribution<int> d(1, 3);
        std::vector<int> h(500 * 500 * 500);
        for (auto& v : h) v = d(rng);
        if (!run_case(h, 500, 500, 500, 2)) return 1;  // perf shape
    }
    return 0;
}
