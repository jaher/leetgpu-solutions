// Spec: GPT-2 transformer block (hard)
// LeetGPU challenge 74: pre-norm block, LN1 -> QKV -> 12-head non-causal SDPA ->
// attn proj -> +residual -> LN2 -> fc+GELU -> proj -> +residual. Weight offsets
// per the statement packing table. GELU tanh approximation, LN eps 1e-5.
// Tolerance 2e-3 + 2e-3 rel (fp32 chain: 1024-deep GEMMs with residual adds;
// double reference, platform-magnitude noise ~1e-3).
// Perf: seq_len=1024.
// Signature: solve(x, weights, output, seq_len)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* x, const float* weights, float* output, int seq_len);

// offsets
static const int W_G1 = 0, W_B1 = 768, W_WQKV = 1536, W_BQKV = 1771008,
    W_WATTN = 1773312, W_BATTN = 2363136, W_G2 = 2363904, W_B2 = 2364672,
    W_WFC = 2365440, W_BFC = 4724736, W_WPROJ = 4727808, W_BPROJ = 7087104;
static const int W_TOTAL = 7087872;

static bool run_case(const std::vector<float>& x, const std::vector<float>& w,
                     int T, const char* tag) {
    const int C = 768, H = 12, DK = 64, F = 3072;
    int* d_x = (int*)cuda_malloc_f((size_t)T * C);
    int* d_w = (int*)cuda_malloc_f(W_TOTAL);
    int* d_out = (int*)cuda_malloc_f((size_t)T * C);
    std::vector<float> g((size_t)T * C, 777.0f);
    cuda_memcpy_h2d(d_out, g.data(), (size_t)T * C * 4);
    cuda_memcpy_h2d(d_x, x.data(), (size_t)T * C * 4);
    cuda_memcpy_h2d(d_w, w.data(), (size_t)W_TOTAL * 4);
    solve((float*)d_x, (float*)d_w, (float*)d_out, T);
    cuda_sync();
    // double reference
    auto gelu = [](double v) {
        return 0.5 * v * (1.0 + tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
    };
    auto ln = [&](const std::vector<float>& in, int row, int goff,
                  std::vector<float>& out) {
        double mean = 0;
        for (int j = 0; j < C; j++) mean += in[(size_t)row * C + j];
        mean /= C;
        double var = 0;
        for (int j = 0; j < C; j++) {
            double d = in[(size_t)row * C + j] - mean;
            var += d * d;
        }
        var /= C;
        double rstd = 1.0 / sqrt(var + 1e-5);
        for (int j = 0; j < C; j++)
            out[(size_t)row * C + j] = (float)((in[(size_t)row * C + j] - mean) * rstd) *
                                       w[goff + j] + w[goff + C + j];
    };
    auto matmul_bias = [&](const std::vector<float>& in, int M, int K, int N, int woff,
                           std::vector<float>& out) {
        // out[m][n] = sum_k in[m][k] * W[k][n] + bias[n]; W is (K,N) at woff,
        // bias at woff + K*N
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                double acc = 0;
                for (int k = 0; k < K; k++)
                    acc += (double)in[(size_t)m * K + k] * (double)w[woff + (size_t)k * N + n];
                out[(size_t)m * N + n] = (float)acc + w[woff + (size_t)K * N + n];
            }
    };
    std::vector<float> xhat((size_t)T * C), qkv((size_t)T * 2304), attn((size_t)T * C),
        proj((size_t)T * C), x1((size_t)T * C), xhat2((size_t)T * C),
        fcn((size_t)T * F), fcg((size_t)T * F), proj2((size_t)T * C);
    for (int i = 0; i < T; i++) ln(x, i, W_G1, xhat);
    matmul_bias(xhat, T, C, 2304, W_WQKV, qkv);
    // attention: heads are row-major column slices [h*64, (h+1)*64) of (T,2304)
    for (int h = 0; h < H; h++) {
        int off = h * DK;
        for (int m = 0; m < T; m++) {
            std::vector<double> sc(T);
            double mx = -1e30;
            for (int n = 0; n < T; n++) {
                double acc = 0;
                for (int c = 0; c < DK; c++)
                    acc += (double)qkv[(size_t)m * 2304 + off + c] *
                           (double)qkv[(size_t)n * 2304 + C + off + c];
                sc[n] = acc * 0.125;
                if (sc[n] > mx) mx = sc[n];
            }
            double L = 0;
            for (int n = 0; n < T; n++) { sc[n] = exp(sc[n] - mx); L += sc[n]; }
            for (int c = 0; c < DK; c++) {
                double acc = 0;
                for (int n = 0; n < T; n++)
                    acc += sc[n] * (double)qkv[(size_t)n * 2304 + 2 * C + off + c];
                attn[(size_t)m * C + off + c] = (float)(acc / L);
            }
        }
    }
    matmul_bias(attn, T, C, C, W_WATTN, proj);
    for (size_t i = 0; i < (size_t)T * C; i++) x1[i] = x[i] + proj[i];
    for (int i = 0; i < T; i++) ln(x1, i, W_G2, xhat2);
    matmul_bias(xhat2, T, C, F, W_WFC, fcn);
    for (size_t i = 0; i < (size_t)T * F; i++) fcg[i] = (float)gelu(fcn[i]);
    matmul_bias(fcg, T, F, C, W_WPROJ, proj2);
    std::vector<float> ref((size_t)T * C);
    for (size_t i = 0; i < (size_t)T * C; i++) ref[i] = x1[i] + proj2[i];

    std::vector<float> got((size_t)T * C);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)T * C * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 2e-3f + 2e-3f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s T=%d: %s", tag, T, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first], first == SIZE_MAX ? 0.f : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

static void fill_weights(std::vector<float>& w, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 0.15f);
    for (auto& v : w) v = nd(rng);
    // LN gammas ~1, betas ~0 (realistic init)
    for (int j = 0; j < 768; j++) { w[W_G1 + j] = 1.0f; w[W_B1 + j] = 0.0f; }
    for (int j = 0; j < 768; j++) { w[W_G2 + j] = 1.0f; w[W_B2 + j] = 0.0f; }
}

extern "C" int run_spec() {
    std::mt19937 rng(74);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    // tiny: T=4 (statement example shape)
    {
        int T = 4;
        std::vector<float> x((size_t)T * 768), w(W_TOTAL);
        for (auto& v : x) v = ud(rng);
        fill_weights(w, rng);
        if (!run_case(x, w, T, "tiny")) return 1;
    }
    // T=1
    {
        int T = 1;
        std::vector<float> x((size_t)T * 768), w(W_TOTAL);
        for (auto& v : x) v = ud(rng);
        fill_weights(w, rng);
        if (!run_case(x, w, T, "single-token")) return 1;
    }
    // T=64 with non-trivial LN params
    {
        int T = 64;
        std::vector<float> x((size_t)T * 768), w(W_TOTAL);
        for (auto& v : x) v = ud(rng);
        std::normal_distribution<float> nd(0.0f, 0.15f);
        for (auto& v : w) v = nd(rng);
        // scaled-up x: offset + spread (LN statistics exercise)
        for (auto& v : x) v = v * 4.0f + 12.0f;
        if (!run_case(x, w, T, "offset-x")) return 1;
    }
    // moderate T=256
    {
        int T = 256;
        std::vector<float> x((size_t)T * 768), w(W_TOTAL);
        for (auto& v : x) v = ud(rng);
        fill_weights(w, rng);
        if (!run_case(x, w, T, "moderate")) return 1;
    }
    // perf shape T=1024 (reference is O(T^2 * DK) per head + GEMMs: ~1 min)
    {
        int T = 1024;
        std::vector<float> x((size_t)T * 768), w(W_TOTAL);
        for (auto& v : x) v = ud(rng);
        fill_weights(w, rng);
        if (!run_case(x, w, T, "perf-shape")) return 1;
    }
    printf("gpt2-block: all ok\n");
    return 0;
}
