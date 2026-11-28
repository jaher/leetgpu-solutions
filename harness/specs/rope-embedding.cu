// Spec: RoPE Embedding (medium)
// LeetGPU challenge 61: rotate_half form, output = Q*cos + rotate_half(Q)*sin
// with cos/sin (M,D) tables already half-duplicated. tol 1e-4.
// Perf: M=1M, D=128.
// Signature: solve(const float* Q, const float* cos, const float* sin,
//                  float* output, int M, int D)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* Q, const float* cos, const float* sin, float* output, int M,
                      int D);

static bool run_case(int M, int D, unsigned seed) {
    size_t n = (size_t)M * D;
    float *Q = cuda_malloc_f(n), *C = cuda_malloc_f(n), *S = cuda_malloc_f(n), *O = cuda_malloc_f(n);
    fill_random_f(Q, n, -5.0f, 5.0f, seed);
    fill_random_f(C, n, -1.0f, 1.0f, seed + 1);
    fill_random_f(S, n, -1.0f, 1.0f, seed + 2);
    // half-duplicate the tables like _half_split does
    {
        std::vector<float> hc, hs;
        download_f(C, n, hc);
        download_f(S, n, hs);
        for (int r = 0; r < M; r++)
            for (int i = D / 2; i < D; i++) {
                hc[(size_t)r * D + i] = hc[(size_t)r * D + (i - D / 2)];
                hs[(size_t)r * D + i] = hs[(size_t)r * D + (i - D / 2)];
            }
        upload_f(C, hc);
        upload_f(S, hs);
    }

    solve(Q, C, S, O, M, D);
    cuda_sync();

    std::vector<float> hq, hc, hs, href(n, 0.0f);
    download_f(Q, n, hq);
    download_f(C, n, hc);
    download_f(S, n, hs);
    int half = D / 2;
    for (int r = 0; r < M; r++) {
        const float* q = hq.data() + (size_t)r * D;
        const float* c = hc.data() + (size_t)r * D;
        const float* s = hs.data() + (size_t)r * D;
        float* o = href.data() + (size_t)r * D;
        for (int i = 0; i < half; i++) {
            o[i] = q[i] * c[i] + (-q[i + half]) * s[i];
            o[i + half] = q[i + half] * c[i + half] + q[i] * s[i + half];
        }
    }

    std::string detail;
    bool ok = compare_f(O, href.data(), n, 1e-4f, 1e-4f, detail);
    if (!ok) fprintf(stderr, "rope %dx%d: %s\n", M, D, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(1, 2, 1)) return 1;        // minimal half
    if (!run_case(2, 4, 2)) return 1;
    if (!run_case(4, 8, 3)) return 1;
    if (!run_case(16, 12, 4)) return 1;      // D not multiple of 4
    if (!run_case(64, 128, 5)) return 1;
    if (!run_case(1024 * 1024, 128, 6)) return 1;  // perf shape
    return 0;
}
