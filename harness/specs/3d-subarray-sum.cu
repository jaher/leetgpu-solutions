// Spec: 3D Subarray Sum (medium)
// LeetGPU challenge 49: sum over input[S_DEP..E_DEP][S_ROW..E_ROW][S_COL..E_COL],
// int32 exact. Perf: 500^3, S_DEP=11 E_DEP=498, S_ROW=0 E_ROW=499,
// S_COL=0 E_COL=499 (per upstream perf test).
// Signature: solve(const int* input, int* output, int N, int M, int K,
//                  int S_DEP, int E_DEP, int S_ROW, int E_ROW, int S_COL, int E_COL)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const int* input, int* output, int N, int M, int K, int S_DEP, int E_DEP,
                      int S_ROW, int E_ROW, int S_COL, int E_COL);

static bool run_case(const std::vector<int>& h, int n, int m, int k, int sd, int ed, int sr,
                     int er, int sc, int ec) {
    int total = n * m * k;
    int* d_in = (int*)cuda_malloc_i(total);
    int* d_out = (int*)cuda_malloc_i(1);
    cuda_memcpy_h2d(d_in, h.data(), total * sizeof(int));
    int zero = 0;
    cuda_memcpy_h2d(d_out, &zero, 4);

    solve(d_in, d_out, n, m, k, sd, ed, sr, er, sc, ec);
    cuda_sync();

    long long ref = 0;
    for (int d = sd; d <= ed; d++)
        for (int r = sr; r <= er; r++)
            for (int c = sc; c <= ec; c++) ref += h[(((size_t)d * m) + r) * k + c];
    int got;
    cuda_memcpy_d2h(&got, d_out, 4);
    bool ok = ((long long)got == ref);
    if (!ok)
        fprintf(stderr, "3d-subarray-sum %dx%dx%d: got %d want %lld\n", n, m, k, got, ref);
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    // 2x2x2 array
    if (!run_case({1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2, 0, 1, 0, 1, 0, 1)) return 1;
    if (!run_case({1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2, 1, 1, 0, 1, 0, 1)) return 1;  // one depth
    if (!run_case({9, 8, 7, 6, 5, 4, 3, 2}, 2, 2, 2, 0, 1, 1, 1, 0, 1)) return 1;
    {
        std::mt19937 rng(49);
        std::uniform_int_distribution<int> d(1, 11);
        std::vector<int> h(500 * 500 * 500);
        for (auto& v : h) v = d(rng);
        if (!run_case(h, 500, 500, 500, 11, 498, 0, 499, 0, 499)) return 1;  // perf shape
    }
    return 0;
}
