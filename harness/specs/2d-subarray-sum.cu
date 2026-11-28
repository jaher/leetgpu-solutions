// Spec: 2D Subarray Sum (medium)
// LeetGPU challenge 48: sum input[S_ROW..E_ROW][S_COL..E_COL], int32 exact.
// Perf: 10000x10000, S_ROW=0 E_ROW=9998 S_COL=1 E_COL=9999.
// Signature: solve(const int* input, int* output, int N, int M, int S_ROW,
//                  int E_ROW, int S_COL, int E_COL)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const int* input, int* output, int N, int M, int S_ROW, int E_ROW,
                      int S_COL, int E_COL);

static bool run_case(const std::vector<int>& h, int N, int M, int sr, int er, int sc, int ec) {
    int total = N * M;
    int* d_in = (int*)cuda_malloc_i(total);
    int* d_out = (int*)cuda_malloc_i(1);
    cuda_memcpy_h2d(d_in, h.data(), total * sizeof(int));
    int zero = 0;
    cuda_memcpy_h2d(d_out, &zero, 4);

    solve(d_in, d_out, N, M, sr, er, sc, ec);
    cuda_sync();

    long long ref = 0;
    for (int r = sr; r <= er; r++)
        for (int c = sc; c <= ec; c++) ref += h[(size_t)r * M + c];
    int got;
    cuda_memcpy_d2h(&got, d_out, 4);
    bool ok = ((long long)got == ref);
    if (!ok)
        fprintf(stderr, "2d-subarray-sum %dx%d rows[%d..%d] cols[%d..%d]: got %d want %lld\n", N, M,
                sr, er, sc, ec, got, ref);
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case({1, 2, 3, 4, 5, 6, 7, 8, 9}, 3, 3, 0, 1, 1, 2)) return 1;  // 23
    if (!run_case({1, 2, 3, 4}, 2, 2, 0, 1, 0, 1)) return 1;                 // full
    if (!run_case({5, 6}, 1, 2, 0, 0, 1, 1)) return 1;                       // single elem
    {
        std::mt19937 rng(48);
        std::uniform_int_distribution<int> d(1, 11);
        std::vector<int> h(10000 * 10000);
        for (auto& v : h) v = d(rng);
        if (!run_case(h, 10000, 10000, 0, 9998, 1, 9999)) return 1;  // perf shape
    }
    return 0;
}
