// Spec: Count Array Element (medium)
// LeetGPU challenge 43: count of input[i] == K over N int32 values.
// Exact (integer). Perf: N=100M, values [1, 100001), K=501010 (absent ->
// count 0). Out pre-zeroed.
// Signature: solve(const int* input, int* output, int N, int K)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const int* input, int* output, int N, int K);

static bool run_case(const std::vector<int>& h, int K) {
    int N = (int)h.size();
    int* d_in = (int*)cuda_malloc_i(N);
    int* d_out = (int*)cuda_malloc_i(1);
    cuda_memcpy_h2d(d_in, h.data(), N * sizeof(int));
    int zero = 0;
    cuda_memcpy_h2d(d_out, &zero, 4);

    solve(d_in, d_out, N, K);
    cuda_sync();

    int ref = 0;
    for (int v : h) ref += (v == K);
    int got;
    cuda_memcpy_d2h(&got, d_out, 4);
    bool ok = (got == ref);
    if (!ok) fprintf(stderr, "count N=%d K=%d: got %d want %d\n", N, K, got, ref);
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case({1, 2, 3, 2, 2}, 2)) return 1;
    if (!run_case({5, 5, 5, 5}, 5)) return 1;
    if (!run_case({1, 2, 3}, 99)) return 1;   // absent -> 0
    if (!run_case({42}, 42)) return 1;
    {
        std::mt19937 rng(43);
        std::uniform_int_distribution<int> d(1, 100001);
        std::vector<int> h(1000000);
        for (auto& v : h) v = d(rng);
        if (!run_case(h, 501010)) return 1;  // absent at this range
        // inject known count
        for (int i = 0; i < 1000; i++) h[i * 100] = 777;
        if (!run_case(h, 777)) return 1;
    }
    return 0;
}
