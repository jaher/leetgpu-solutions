// Spec: Softmax Attention (medium)
// LeetGPU challenge 6: output(M,d) = softmax_dim1(Q(M,d) K(N,d)^T / sqrt(d)) V(N,d).
// Q rows x keys; softmax over the N dimension (dim=1 of the MxN score matrix).
// tol 1e-4. Perf shape: M=512, N=256, d=128.
// Signature: solve(const float* Q, const float* K, const float* V, float* output,
//                  int M, int N, int d)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <string>

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int N,
                      int d);

static bool run_case(int M, int N, int d, unsigned seed) {
    size_t nq = (size_t)M * d, nk = (size_t)N * d, no = (size_t)M * d, ns = (size_t)M * N;
    float *Q = cuda_malloc_f(nq), *K = cuda_malloc_f(nk), *V = cuda_malloc_f(nk),
          *out = cuda_malloc_f(no);
    fill_random_f(Q, nq, -0.1f, 0.1f, seed);
    fill_random_f(K, nk, -0.1f, 0.1f, seed + 1);
    fill_random_f(V, nk, -0.1f, 0.1f, seed + 2);

    solve(Q, K, V, out, M, N, d);
    cuda_sync();

    std::vector<float> hq, hk, hv, href(no, 0.0f);
    download_f(Q, nq, hq);
    download_f(K, nk, hk);
    download_f(V, nk, hv);
    double scale = sqrt((double)d);
    for (int m = 0; m < M; m++) {
        // scores + softmax over n
        std::vector<double> s(N);
        double mx = -1e300;
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            for (int i = 0; i < d; i++)
                acc += (double)hq[(size_t)m * d + i] * (double)hk[(size_t)n * d + i];
            s[n] = acc / scale;
            if (s[n] > mx) mx = s[n];
        }
        double sum = 0.0;
        for (int n = 0; n < N; n++) { s[n] = exp(s[n] - mx); sum += s[n]; }
        for (int j = 0; j < d; j++) {
            double acc = 0.0;
            for (int n = 0; n < N; n++)
                acc += s[n] / sum * (double)hv[(size_t)n * d + j];
            href[(size_t)m * d + j] = (float)acc;
        }
    }

    std::string detail;
    bool ok = compare_f(out, href.data(), no, 1e-4f, 1e-4f, detail);
    if (!ok) fprintf(stderr, "softmax-attention %dx%dx%d: %s\n", M, N, d, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(2, 2, 4, 1)) return 1;
    if (!run_case(3, 3, 5, 2)) return 1;      // zeros case
    if (!run_case(4, 16, 8, 3)) return 1;
    if (!run_case(64, 128, 32, 4)) return 1;  // functional large
    if (!run_case(512, 256, 128, 5)) return 1;  // perf shape
    return 0;
}
