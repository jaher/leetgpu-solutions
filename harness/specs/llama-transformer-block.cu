// Spec: Llama transformer block (hard)
// LeetGPU challenge 93: RMSNorm (eps 1e-5, no bias) -> GQA projections (8Q/2KV,
// dk=64) -> RoPE (pairs (c,c+32), cos/sin tables (T,32)) -> CAUSAL attention ->
// W_O -> +residual -> RMSNorm2 -> SwiGLU FFN (gate/up 1408, down 512) ->
// +residual. Weights (out_dim, in_dim) row-major, no biases.
// Tolerance 2e-3 + 2e-3 rel (fp32 chain through 2048-deep GEMMs; double ref).
// Perf: seq_len=2048.
// Signature: solve(x, weights, cos, sin, output, seq_len)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* x, const float* weights, const float* cos,
                      const float* sin, float* output, int seq_len);

static const int L_W1 = 0, L_WQ = 512, L_WK = 262656, L_WV = 328192,
    L_WO = 393728, L_W2 = 655872, L_WGATE = 656384, L_WUP = 1377280,
    L_WDOWN = 2098176;
static const int L_TOTAL = 2819072;

static bool run_case(const std::vector<float>& x, const std::vector<float>& w,
                     const std::vector<float>& cos, const std::vector<float>& sin,
                     int T, const char* tag) {
    const int C = 512, DK = 64, NQ = 8, NKV = 2, F = 1408, HALF = 32;
    int* d_x = (int*)cuda_malloc_f((size_t)T * C);
    int* d_w = (int*)cuda_malloc_f(L_TOTAL);
    int* d_cos = (int*)cuda_malloc_f((size_t)T * HALF);
    int* d_sin = (int*)cuda_malloc_f((size_t)T * HALF);
    int* d_out = (int*)cuda_malloc_f((size_t)T * C);
    std::vector<float> g((size_t)T * C, 777.0f);
    cuda_memcpy_h2d(d_out, g.data(), (size_t)T * C * 4);
    cuda_memcpy_h2d(d_x, x.data(), (size_t)T * C * 4);
    cuda_memcpy_h2d(d_w, w.data(), (size_t)L_TOTAL * 4);
    cuda_memcpy_h2d(d_cos, cos.data(), (size_t)T * HALF * 4);
    cuda_memcpy_h2d(d_sin, sin.data(), (size_t)T * HALF * 4);
    solve((float*)d_x, (float*)d_w, (float*)d_cos, (float*)d_sin, (float*)d_out, T);
    cuda_sync();
    // double reference
    auto rmsnorm = [&](const std::vector<double>& in, int row, int woff,
                       std::vector<double>& out) {
        double ms = 0;
        for (int j = 0; j < C; j++) ms += in[(size_t)row * C + j] * in[(size_t)row * C + j];
        double rstd = 1.0 / sqrt(ms / C + 1e-5);
        for (int j = 0; j < C; j++)
            out[(size_t)row * C + j] = in[(size_t)row * C + j] * rstd * (double)w[woff + j];
    };
    auto matmul_tb = [&](const std::vector<double>& in, int M, int K, int N, int woff,
                         std::vector<double>& out) {
        // out[m][n] = sum_k in[m][k] * W[n][k]; W is (N,K) row-major at woff
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                double acc = 0;
                for (int k = 0; k < K; k++)
                    acc += in[(size_t)m * K + k] * (double)w[woff + (size_t)n * K + k];
                out[(size_t)m * N + n] = acc;
            }
    };
    auto rope = [&](std::vector<double>& qk, int cols) {
        // pairs (c, c+32) live WITHIN each 64-wide head — head base resets per head
        for (int t = 0; t < T; t++)
            for (int hb = 0; hb < cols / (2 * HALF); hb++)
                for (int c = 0; c < HALF; c++) {
                    double a = qk[(size_t)t * cols + hb * 2 * HALF + c];
                    double b = qk[(size_t)t * cols + hb * 2 * HALF + c + HALF];
                    double cs = cos[(size_t)t * HALF + c], sn = sin[(size_t)t * HALF + c];
                    qk[(size_t)t * cols + hb * 2 * HALF + c] = a * cs - b * sn;
                    qk[(size_t)t * cols + hb * 2 * HALF + c + HALF] = a * sn + b * cs;
                }
    };
    std::vector<double> xd(x.begin(), x.end());
    std::vector<double> xhat((size_t)T * C), q((size_t)T * NQ * DK), k((size_t)T * NKV * DK),
        v((size_t)T * NKV * DK), attn((size_t)T * C), proj((size_t)T * C),
        x1((size_t)T * C), xhat2((size_t)T * C), gate((size_t)T * F), up((size_t)T * F),
        h((size_t)T * F), p2((size_t)T * C), ref((size_t)T * C);
    for (int t = 0; t < T; t++) rmsnorm(xd, t, L_W1, xhat);
    matmul_tb(xhat, T, C, NQ * DK, L_WQ, q);
    matmul_tb(xhat, T, C, NKV * DK, L_WK, k);
    matmul_tb(xhat, T, C, NKV * DK, L_WV, v);
    rope(q, NQ * DK);
    rope(k, NKV * DK);
    // causal GQA attention
    for (int hq = 0; hq < NQ; hq++) {
        int hkv = hq / 4;   // 8 Q heads over 2 KV heads
        for (int m = 0; m < T; m++) {
            std::vector<double> sc(m + 1);
            double mx = -1e30;
            for (int n = 0; n <= m; n++) {
                double acc = 0;
                for (int c = 0; c < DK; c++)
                    acc += q[(size_t)m * (NQ * DK) + hq * DK + c] *
                           k[(size_t)n * (NKV * DK) + hkv * DK + c];
                sc[n] = acc * 0.125;
                if (sc[n] > mx) mx = sc[n];
            }
            double L = 0;
            for (int n = 0; n <= m; n++) { sc[n] = exp(sc[n] - mx); L += sc[n]; }
            for (int c = 0; c < DK; c++) {
                double acc = 0;
                for (int n = 0; n <= m; n++)
                    acc += sc[n] * v[(size_t)n * (NKV * DK) + hkv * DK + c];
                attn[(size_t)m * C + hq * DK + c] = acc / L;
            }
        }
    }
    matmul_tb(attn, T, C, C, L_WO, proj);
    for (size_t i = 0; i < (size_t)T * C; i++) x1[i] = xd[i] + proj[i];
    for (int t = 0; t < T; t++) rmsnorm(x1, t, L_W2, xhat2);
    matmul_tb(xhat2, T, C, F, L_WGATE, gate);
    matmul_tb(xhat2, T, C, F, L_WUP, up);
    for (size_t i = 0; i < (size_t)T * F; i++) {
        double gv = gate[i];
        h[i] = (gv / (1.0 + exp(-gv))) * up[i];
    }
    matmul_tb(h, T, F, C, L_WDOWN, p2);
    for (size_t i = 0; i < (size_t)T * C; i++) ref[i] = x1[i] + p2[i];

    std::vector<float> got((size_t)T * C);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)T * C * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - (float)ref[i]);
        if (df > 2e-3f + 2e-3f * fabsf((float)ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s T=%d: %s", tag, T, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first],
                    first == SIZE_MAX ? 0.f : (float)ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

static void fill_weights(std::vector<float>& w, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 0.1f);
    for (auto& v : w) v = nd(rng);
    for (int j = 0; j < 512; j++) w[L_W1 + j] = 1.0f;
    for (int j = 0; j < 512; j++) w[L_W2 + j] = 1.0f;
}

static void fill_rope(std::vector<float>& cos_t, std::vector<float>& sin_t, int T) {
    for (int t = 0; t < T; t++)
        for (int c = 0; c < 32; c++) {
            // standard RoPE theta: 10000^(-2c/64)
            double theta = pow(10000.0, -2.0 * c / 64.0) * t;
            cos_t[(size_t)t * 32 + c] = (float)::cos(theta);
            sin_t[(size_t)t * 32 + c] = (float)::sin(theta);
        }
}

extern "C" int run_spec() {
    std::mt19937 rng(93);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    // statement example shape T=4
    {
        int T = 4;
        std::vector<float> x((size_t)T * 512), w(L_TOTAL), cos((size_t)T * 32), sin((size_t)T * 32);
        for (auto& v : x) v = ud(rng);
        fill_weights(w, rng);
        fill_rope(cos, sin, T);
        if (!run_case(x, w, cos, sin, T, "tiny")) return 1;
    }
    // T=1
    {
        int T = 1;
        std::vector<float> x((size_t)T * 512), w(L_TOTAL), cos((size_t)T * 32), sin((size_t)T * 32);
        for (auto& v : x) v = ud(rng);
        fill_weights(w, rng);
        fill_rope(cos, sin, T);
        if (!run_case(x, w, cos, sin, T, "single-token")) return 1;
    }
    // T=64 with non-trivial RMSNorm scales and offset x
    {
        int T = 64;
        std::vector<float> x((size_t)T * 512), w(L_TOTAL), cos((size_t)T * 32), sin((size_t)T * 32);
        for (auto& v : x) v = ud(rng) * 4.0f + 12.0f;
        std::normal_distribution<float> nd(0.0f, 0.1f);
        for (auto& v : w) v = nd(rng);
        for (int j = 0; j < 512; j++) w[L_W1 + j] = 0.5f + (float)(rng() % 100) / 100.0f;
        for (int j = 0; j < 512; j++) w[L_W2 + j] = 0.5f + (float)(rng() % 100) / 100.0f;
        fill_rope(cos, sin, T);
        if (!run_case(x, w, cos, sin, T, "offset-x")) return 1;
    }
    // moderate T=256
    {
        int T = 256;
        std::vector<float> x((size_t)T * 512), w(L_TOTAL), cos((size_t)T * 32), sin((size_t)T * 32);
        for (auto& v : x) v = ud(rng);
        fill_weights(w, rng);
        fill_rope(cos, sin, T);
        if (!run_case(x, w, cos, sin, T, "moderate")) return 1;
    }
    // perf shape T=2048
    {
        int T = 2048;
        std::vector<float> x((size_t)T * 512), w(L_TOTAL), cos((size_t)T * 32), sin((size_t)T * 32);
        for (auto& v : x) v = ud(rng);
        fill_weights(w, rng);
        fill_rope(cos, sin, T);
        if (!run_case(x, w, cos, sin, T, "perf-shape")) return 1;
    }
    printf("llama-transformer-block: all ok\n");
    return 0;
}
