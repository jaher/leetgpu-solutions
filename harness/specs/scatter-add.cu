// Spec: Scatter Add (medium)
// LeetGPU challenge 125: output[index[n]] += src[n, :] (index_add along dim 0).
// Reference zeroes output then index_add_ — the solve receives an UNINITIALIZED
// output buffer and must zero it itself before accumulating.
// Signature: solve(const float* src, const int* index, float* output, int N, int D, int M)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>

extern "C" void solve(const float* src, const int* index, float* output, int N, int D, int M);

static bool check(const std::vector<float>& src, const std::vector<int>& index,
                  const float* out_d, int N, int D, int M, const char* tag) {
    std::vector<double> ref((size_t)M * D, 0.0);
    for (int n = 0; n < N; n++)
        for (int d = 0; d < D; d++)
            ref[(size_t)index[n] * D + d] += src[(size_t)n * D + d];
    std::vector<float> got((size_t)M * D);
    cuda_memcpy_d2h(got.data(), out_d, (size_t)M * D * sizeof(float));
    std::vector<float> reff((size_t)M * D);
    for (size_t i = 0; i < reff.size(); i++) reff[i] = (float)ref[i];
    std::string detail;
    bool ok = compare_f(got.data(), reff.data(), (size_t)M * D, 1e-4f, 1e-4f, detail);
    if (!ok) fprintf(stderr, "scatter-add %s N=%d D=%d M=%d: %s\n", tag, N, D, M, detail.c_str());
    return ok;
}

static bool run_case(int N, int D, int M, unsigned seed, float lo = -1.0f, float hi = 1.0f,
                     int index_mode = 0) {  // 0=random, 1=all-same(hot)
    size_t ns = (size_t)N * D;
    float* d_src = cuda_malloc_f(ns);
    int* d_idx = cuda_malloc_i(N);
    float* d_out = cuda_malloc_f((size_t)M * D);
    fill_random_f(d_src, ns, lo, hi, seed);
    {
        std::vector<int> h(N);
        if (index_mode == 1) {
            for (auto& v : h) v = M / 2;
        } else {
            for (int i = 0; i < N; i++) h[i] = (int)((i * 2654435761u + seed) % (unsigned)M);
        }
        upload_i(d_idx, h);
    }
    // garbage-fill the output (the solve must zero it)
    fill_random_f(d_out, (size_t)M * D, -1000.0f, 1000.0f, seed + 77);
    std::vector<float> h_src;
    std::vector<int> h_idx;
    download_f(d_src, ns, h_src);
    download_i(d_idx, N, h_idx);
    solve(d_src, d_idx, d_out, N, D, M);
    cuda_sync();
    bool ok = check(h_src, h_idx, d_out, N, D, M, index_mode ? "hot" : "random");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    // example
    {
        std::vector<float> src = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<int> index = {0, 2, 0, 1};
        float* ds = cuda_malloc_f(8);
        int* di = cuda_malloc_i(4);
        float* dout = cuda_malloc_f(6);
        upload_f(ds, src);
        upload_i(di, index);
        solve(ds, di, dout, 4, 2, 3);
        cuda_sync();
        std::vector<float> got(6);
        cuda_memcpy_d2h(got.data(), dout, 24);
        // row0: 1+5=6, 2+6=8; row1: 7,8; row2: 3,4
        float want[6] = {6, 8, 7, 8, 3, 4};
        for (int i = 0; i < 6; i++)
            if (std::fabs(got[i] - want[i]) > 1e-5f) {
                fprintf(stderr, "scatter-add example [%d]: got %f want %f\n", i, got[i], want[i]);
                return 1;
            }
        cuda_free_all();
    }
    if (!run_case(1, 1, 1, 1)) return 1;
    if (!run_case(2, 3, 4, 2)) return 1;                      // rows receiving nothing -> zero
    if (!run_case(16, 4, 4, 3)) return 1;                     // zero src
    if (!run_case(1024, 8, 16, 4, -1.0f, 1.0f, 1)) return 1;  // hot row (max contention)
    if (!run_case(32, 32, 8, 5, -10.0f, 10.0f)) return 1;
    if (!run_case(100, 30, 7, 6)) return 1;
    if (!run_case(255, 64, 300, 7)) return 1;
    if (!run_case(512, 128, 64, 8, -5.0f, 5.0f)) return 1;
    if (!run_case(4096, 256, 1000, 9)) return 1;
    return 0;
}
