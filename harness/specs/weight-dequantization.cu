// Spec: Weight Dequantization (medium)
// LeetGPU challenge 64: Y[m,n] = X[m,n] * S[m/T, n/T], T = TILE_SIZE.
// Perf: 8192x8192, T=128. tol 1e-5.
// Signature: solve(const float* X, const float* S, float* Y, int M, int N,
//                  int TILE_SIZE)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* X, const float* S, float* Y, int M, int N, int TILE_SIZE);

static bool run_case(int M, int N, int T, unsigned seed) {
    int sr = (M + T - 1) / T, sc = (N + T - 1) / T;
    size_t nx = (size_t)M * N, ns = (size_t)sr * sc;
    float *X = cuda_malloc_f(nx), *S = cuda_malloc_f(ns), *Y = cuda_malloc_f(nx);
    fill_random_f(X, nx, -5.0f, 5.0f, seed);
    fill_random_f(S, ns, -2.0f, 2.0f, seed + 1);

    solve(X, S, Y, M, N, T);
    cuda_sync();

    std::vector<float> hx, hs, href(nx, 0.0f);
    download_f(X, nx, hx);
    download_f(S, ns, hs);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++)
            href[(size_t)m * N + n] =
                hx[(size_t)m * N + n] * hs[(size_t)(m / T) * sc + (n / T)];

    std::string detail;
    bool ok = compare_f(Y, href.data(), nx, 1e-5f, 1e-5f, detail);
    if (!ok) fprintf(stderr, "dequant %dx%d T=%d: %s\n", M, N, T, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(4, 4, 2, 1)) return 1;      // exact tiles
    if (!run_case(5, 7, 2, 2)) return 1;      // ragged tiles
    if (!run_case(16, 16, 16, 3)) return 1;
    if (!run_case(100, 64, 4, 4)) return 1;   // T=4 (float4 path boundary)
    if (!run_case(64, 63, 8, 5)) return 1;    // N not multiple of 4 (scalar path)
    if (!run_case(8192, 8192, 128, 6)) return 1;  // perf shape
    return 0;
}
