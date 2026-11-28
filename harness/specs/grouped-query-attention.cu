// Spec: Grouped Query Attention (medium)
// LeetGPU challenge 80: GQA, full attention. tol 1e-4.
// Perf: 32 Q heads, 8 KV heads, S=1024, D=128.
// Signature: solve(const float* Q, const float* K, const float* V,
//                  float* output, int num_q_heads, int num_kv_heads,
//                  int seq_len, int head_dim)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* Q, const float* K, const float* V, float* output,
                      int num_q_heads, int num_kv_heads, int seq_len, int head_dim);

static bool run_case(int qh, int kvh, int S, int D, unsigned seed, bool zero = false) {
    size_t nq = (size_t)qh * S * D, nkv = (size_t)kvh * S * D;
    float* Q = cuda_malloc_f(nq);
    float* K = cuda_malloc_f(nkv);
    float* V = cuda_malloc_f(nkv);
    float* O = cuda_malloc_f(nq);
    if (zero) {
        std::vector<float> z(nq, 0.0f);
        upload_f(Q, z);
        std::vector<float> z2(nkv, 0.0f);
        upload_f(K, z2);
        upload_f(V, z2);
    } else {
        fill_random_f(Q, nq, -2.0f, 2.0f, seed);
        fill_random_f(K, nkv, -2.0f, 2.0f, seed + 1);
        fill_random_f(V, nkv, -2.0f, 2.0f, seed + 2);
    }

    solve(Q, K, V, O, qh, kvh, S, D);
    cuda_sync();

    std::vector<float> hq, hk, hv, href(nq, 0.0f);
    download_f(Q, nq, hq);
    download_f(K, nkv, hk);
    download_f(V, nkv, hv);
    int groups = qh / kvh;
    double scale = 1.0 / sqrt((double)D);
    for (int h = 0; h < qh; h++) {
        int kv = h / groups;
        for (int m = 0; m < S; m++) {
            std::vector<double> s(S);
            double mx = -1e300;
            for (int n = 0; n < S; n++) {
                double acc = 0.0;
                for (int i = 0; i < D; i++)
                    acc += (double)hq[((size_t)h * S + m) * D + i] *
                           hk[((size_t)kv * S + n) * D + i];
                s[n] = acc * scale;
                if (s[n] > mx) mx = s[n];
            }
            double sum = 0.0;
            for (int n = 0; n < S; n++) {
                s[n] = exp(s[n] - mx);
                sum += s[n];
            }
            for (int i = 0; i < D; i++) {
                double acc = 0.0;
                for (int n = 0; n < S; n++)
                    acc += s[n] / sum * hv[((size_t)kv * S + n) * D + i];
                href[((size_t)h * S + m) * D + i] = (float)acc;
            }
        }
    }

    std::string detail;
    bool ok = compare_f(O, href.data(), nq, 1e-3f, 1e-3f, detail);
    if (!ok) fprintf(stderr, "gqa q=%d kv=%d S=%d D=%d: %s\n", qh, kvh, S, D, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(4, 1, 1, 8, 1)) return 1;          // MQA, single token
    if (!run_case(2, 1, 2, 4, 2)) return 1;
    if (!run_case(4, 2, 4, 8, 3, true)) return 1;    // zero inputs
    if (!run_case(8, 2, 16, 32, 4)) return 1;
    if (!run_case(4, 2, 30, 32, 5)) return 1;        // non-power-2 seq
    if (!run_case(6, 3, 100, 32, 6)) return 1;
    if (!run_case(8, 1, 255, 64, 7)) return 1;       // MQA, non-power-2
    if (!run_case(8, 8, 64, 32, 8)) return 1;        // MHA equivalent
    if (!run_case(8, 2, 128, 64, 9)) return 1;
    if (!run_case(32, 8, 512, 128, 10)) return 1;    // perf shape (reduced S for CPU ref)
    return 0;
}
