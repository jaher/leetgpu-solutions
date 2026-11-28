// Spec: Batch Normalization (medium)
// LeetGPU challenge 40: per-channel (N,C) batchnorm with gamma/beta, biased
// variance, eps=1e-5. tol 1e-5. Perf: N=5000, C=512.
// Signature: solve(const float* input, const float* gamma, const float* beta,
//                  float* output, int N, int C, float eps)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* input, const float* gamma, const float* beta, float* output,
                      int N, int C, float eps);

static bool run_case(int N, int C, unsigned seed) {
    size_t n = (size_t)N * C;
    float* X = cuda_malloc_f(n);
    float* G = cuda_malloc_f(C);
    float* B = cuda_malloc_f(C);
    float* O = cuda_malloc_f(n);
    fill_random_f(X, n, -10.0f, 10.0f, seed);
    fill_random_f(G, C, 0.5f, 2.0f, seed + 1);
    fill_random_f(B, C, -2.0f, 2.0f, seed + 2);

    solve(X, G, B, O, N, C, 1e-5f);
    cuda_sync();

    std::vector<float> hx, hg, hb, href(n, 0.0f);
    download_f(X, n, hx);
    download_f(G, C, hg);
    download_f(B, C, hb);
    std::vector<double> mean(C, 0.0), var(C, 0.0);
    for (int i = 0; i < N; i++)
        for (int c = 0; c < C; c++) mean[c] += hx[(size_t)i * C + c];
    for (int c = 0; c < C; c++) mean[c] /= N;
    for (int i = 0; i < N; i++)
        for (int c = 0; c < C; c++) {
            double d = hx[(size_t)i * C + c] - mean[c];
            var[c] += d * d;
        }
    for (int c = 0; c < C; c++) var[c] /= N;  // biased
    for (int i = 0; i < N; i++)
        for (int c = 0; c < C; c++) {
            double norm = (hx[(size_t)i * C + c] - mean[c]) / sqrt(var[c] + 1e-5);
            href[(size_t)i * C + c] = (float)(hg[c] * norm + hb[c]);
        }

    std::string detail;
    bool ok = compare_f(O, href.data(), n, 1e-4f, 1e-4f, detail);
    if (!ok) fprintf(stderr, "batchnorm %dx%d: %s\n", N, C, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(1, 1, 1)) return 1;     // single element: var=0, eps path
    if (!run_case(4, 3, 2)) return 1;
    if (!run_case(100, 16, 3)) return 1;
    if (!run_case(5000, 512, 4)) return 1;  // perf shape
    return 0;
}
