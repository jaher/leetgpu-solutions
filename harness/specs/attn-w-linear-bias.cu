// Spec: Attention with Linear Biases (medium)
// LeetGPU challenge 55: attn = softmax_dim1(Q·K^T/sqrt(d) + alpha*(m-n))·V.
// tol 1e-4. Perf: M=N=2048, d=1024, alpha=0.5.
// Signature: solve(const float* Q, const float* K, const float* V,
//                  float* output, int M, int N, int d, float alpha)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <string>

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int N,
                      int d, float alpha);

static bool run_case(int M, int N, int d, float alpha, unsigned seed) {
    size_t nq = (size_t)M * d, nk = (size_t)N * d, no = (size_t)M * d;
    float *Q = cuda_malloc_f(nq), *K = cuda_malloc_f(nk), *V = cuda_malloc_f(nk),
          *O = cuda_malloc_f(no);
    fill_random_f(Q, nq, -0.1f, 0.1f, seed);
    fill_random_f(K, nk, -0.1f, 0.1f, seed + 1);
    fill_random_f(V, nk, -0.1f, 0.1f, seed + 2);

    solve(Q, K, V, O, M, N, d, alpha);
    cuda_sync();

    std::vector<float> hq, hk, hv, href(no, 0.0f);
    download_f(Q, nq, hq);
    download_f(K, nk, hk);
    download_f(V, nk, hv);
    double scale = sqrt((double)d);
    for (int m = 0; m < M; m++) {
        std::vector<double> s(N);
        double mx = -1e300;
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            for (int i = 0; i < d; i++)
                acc += (double)hq[(size_t)m * d + i] * hk[(size_t)n * d + i];
            s[n] = acc / scale + alpha * (m - n);
            if (s[n] > mx) mx = s[n];
        }
        double sum = 0.0;
        for (int n = 0; n < N; n++) {
            s[n] = exp(s[n] - mx);
            sum += s[n];
        }
        for (int j = 0; j < d; j++) {
            double acc = 0.0;
            for (int n = 0; n < N; n++) acc += s[n] / sum * hv[(size_t)n * d + j];
            href[(size_t)m * d + j] = (float)acc;
        }
    }

    std::string detail;
    bool ok = compare_f(O, href.data(), no, 1e-3f, 1e-3f, detail);
    if (!ok) fprintf(stderr, "alibi %dx%dx%d a=%g: %s\n", M, N, d, alpha, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(2, 2, 4, 0.5f, 1)) return 1;
    if (!run_case(3, 4, 2, 1.0f, 2)) return 1;
    if (!run_case(4, 8, 8, 0.1f, 3)) return 1;
    if (!run_case(64, 128, 32, 0.5f, 4)) return 1;
    if (!run_case(256, 256, 256, 0.5f, 5)) return 1;
    return 0;
}
