// Spec: RMS Normalization (medium)
// LeetGPU challenge 50: rms = sqrt(mean(x²)+eps); out = gamma*x/rms + beta
// with SCALAR gamma/beta. tol 1e-5. Perf: N=100k.
// Signature: solve(const float* input, float gamma, float beta, float* output,
//                  int N, float eps)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <string>

extern "C" void solve(const float* input, float gamma, float beta, float* output, int N,
                      float eps);

static bool run_case(int N, unsigned seed) {
    float* X = cuda_malloc_f(N);
    float* O = cuda_malloc_f(N);
    fill_random_f(X, N, -10.0f, 10.0f, seed);

    solve(X, 1.5f, 0.0f, O, N, 1e-5f);
    cuda_sync();

    std::vector<float> h, href(N);
    download_f(X, N, h);
    double s2 = 0.0;
    for (float v : h) s2 += (double)v * v;
    double rms = sqrt(s2 / N + 1e-5);
    for (int i = 0; i < N; i++) href[i] = (float)(1.5 * h[i] / rms + 0.0);

    std::string detail;
    bool ok = compare_f(O, href.data(), N, 1e-4f, 1e-4f, detail);
    if (!ok) fprintf(stderr, "rmsnorm N=%d: %s\n", N, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(1, 1)) return 1;
    if (!run_case(4, 2)) return 1;
    if (!run_case(1000, 3)) return 1;
    if (!run_case(100000, 4)) return 1;  // perf shape
    return 0;
}
