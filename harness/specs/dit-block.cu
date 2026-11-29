// Spec: DiT block (hard)
// LeetGPU challenge 116: adaLN-Zero diffusion transformer block, d=512, 8 heads
// (dk=64), mlp 2048, LN eps 1e-6 no affine, modulation scales 1+alpha, GELU tanh.
// Reference: CPU double. Tolerance 2e-3 + 2e-3 rel (fp32 chain).
// Perf: B=4, T=1024.
// Signature: solve(x, c, weights, output, batch_size, seq_len)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* x, const float* c, const float* weights,
                      float* output, int batch_size, int seq_len);

static const int D_WADA = 0, D_BADA = 1572864, D_WQKV = 1575936, D_BQKV = 2362368,
    D_WO = 2363904, D_BO = 2626048, D_WFC1 = 2626560, D_BFC1 = 3675136,
    D_WFC2 = 3677184, D_BFC2 = 4725760, D_TOTAL = 4726272;

static double silu(double z) { return z / (1.0 + exp(-z)); }
static double gelu_t(double v) {
    return 0.5 * v * (1.0 + tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
}

static bool run_case(const std::vector<float>& x, const std::vector<float>& c,
                     const std::vector<float>& w, int B, int T, const char* tag) {
    const int C = 512, H = 8, DK = 64, F = 2048;
    int* d_x = (int*)cuda_malloc_f((size_t)B * T * C);
    int* d_c = (int*)cuda_malloc_f((size_t)B * C);
    int* d_w = (int*)cuda_malloc_f(D_TOTAL);
    int* d_o = (int*)cuda_malloc_f((size_t)B * T * C);
    std::vector<float> g((size_t)B * T * C, 777.0f);
    cuda_memcpy_h2d(d_o, g.data(), (size_t)B * T * C * 4);
    cuda_memcpy_h2d(d_x, x.data(), (size_t)B * T * C * 4);
    cuda_memcpy_h2d(d_c, c.data(), (size_t)B * C * 4);
    cuda_memcpy_h2d(d_w, w.data(), (size_t)D_TOTAL * 4);
    solve((float*)d_x, (float*)d_c, (float*)d_w, (float*)d_o, B, T);
    cuda_sync();
    // double reference
    std::vector<float> ref((size_t)B * T * C);
    for (int b = 0; b < B; b++) {
        // modulation
        std::vector<double> mod(3072);
        for (int j = 0; j < 3072; j++) {
            double acc = 0;
            for (int k = 0; k < C; k++)
                acc += silu((double)c[(size_t)b * C + k]) *
                       (double)w[D_WADA + (size_t)j * C + k];
            mod[j] = acc + w[D_BADA + j];
        }
        const double* g_msa = &mod[1024];
        const double* g_mlp = &mod[2560];
        std::vector<double> xa((size_t)T * C), xb((size_t)T * C);
        for (size_t i = 0; i < (size_t)T * C; i++) xa[i] = x[(size_t)b * T * C + i];
        // LN + msa modulate
        std::vector<double> h((size_t)T * C);
        for (int t = 0; t < T; t++) {
            double mean = 0;
            for (int j = 0; j < C; j++) mean += xa[(size_t)t * C + j];
            mean /= C;
            double var = 0;
            for (int j = 0; j < C; j++) {
                double dd = xa[(size_t)t * C + j] - mean;
                var += dd * dd;
            }
            var /= C;
            double rstd = 1.0 / sqrt(var + 1e-6);
            for (int j = 0; j < C; j++)
                h[(size_t)t * C + j] = (xa[(size_t)t * C + j] - mean) * rstd *
                                       (1.0 + mod[512 + j]) + mod[j];
        }
        // QKV projections (out,in): qkv[t][o] = sum_k h[t][k]*W[o][k] + b[o]
        std::vector<double> qkv((size_t)T * 1536);
        for (int t = 0; t < T; t++)
            for (int o = 0; o < 1536; o++) {
                double acc = 0;
                for (int k = 0; k < C; k++)
                    acc += h[(size_t)t * C + k] * (double)w[D_WQKV + (size_t)o * C + k];
                qkv[(size_t)t * 1536 + o] = acc + w[D_BQKV + o];
            }
        // attention per head, non-causal
        std::vector<double> attn((size_t)T * C);
        for (int hd = 0; hd < H; hd++) {
            int off = hd * DK;
            for (int m = 0; m < T; m++) {
                std::vector<double> sc(T);
                double mx = -1e30;
                for (int nn = 0; nn < T; nn++) {
                    double acc = 0;
                    for (int cc = 0; cc < DK; cc++)
                        acc += qkv[(size_t)m * 1536 + off + cc] *
                               qkv[(size_t)nn * 1536 + C + off + cc];
                    sc[nn] = acc * 0.125;
                    if (sc[nn] > mx) mx = sc[nn];
                }
                double L = 0;
                for (int nn = 0; nn < T; nn++) { sc[nn] = exp(sc[nn] - mx); L += sc[nn]; }
                for (int cc = 0; cc < DK; cc++) {
                    double acc = 0;
                    for (int nn = 0; nn < T; nn++)
                        acc += sc[nn] * qkv[(size_t)nn * 1536 + 2 * C + off + cc];
                    attn[(size_t)m * C + off + cc] = acc / L;
                }
            }
        }
        // output projection
        std::vector<double> proj((size_t)T * C);
        for (int t = 0; t < T; t++)
            for (int o = 0; o < C; o++) {
                double acc = 0;
                for (int k = 0; k < C; k++)
                    acc += attn[(size_t)t * C + k] * (double)w[D_WO + (size_t)o * C + k];
                proj[(size_t)t * C + o] = acc + w[D_BO + o];
            }
        // x' = x + g_msa ⊙ proj
        std::vector<double> x1((size_t)T * C);
        for (size_t i = 0; i < (size_t)T * C; i++)
            x1[i] = xa[i] + g_msa[i % C] * proj[i];
        // LN + mlp modulate
        std::vector<double> h2((size_t)T * C);
        for (int t = 0; t < T; t++) {
            double mean = 0;
            for (int j = 0; j < C; j++) mean += x1[(size_t)t * C + j];
            mean /= C;
            double var = 0;
            for (int j = 0; j < C; j++) {
                double dd = x1[(size_t)t * C + j] - mean;
                var += dd * dd;
            }
            var /= C;
            double rstd = 1.0 / sqrt(var + 1e-6);
            for (int j = 0; j < C; j++)
                h2[(size_t)t * C + j] = (x1[(size_t)t * C + j] - mean) * rstd *
                                        (1.0 + mod[2048 + j]) + mod[1536 + j];
        }
        // MLP: GELU(h'·Wfc1^T + b)·Wfc2^T + b2
        std::vector<double> fcn((size_t)T * F), fcg((size_t)T * F), p2((size_t)T * C);
        for (int t = 0; t < T; t++)
            for (int o = 0; o < F; o++) {
                double acc = 0;
                for (int k = 0; k < C; k++)
                    acc += h2[(size_t)t * C + k] * (double)w[D_WFC1 + (size_t)o * C + k];
                fcn[(size_t)t * F + o] = acc + w[D_BFC1 + o];
            }
        for (size_t i = 0; i < (size_t)T * F; i++) fcg[i] = gelu_t(fcn[i]);
        for (int t = 0; t < T; t++)
            for (int o = 0; o < C; o++) {
                double acc = 0;
                for (int k = 0; k < F; k++)
                    acc += fcg[(size_t)t * F + k] * (double)w[D_WFC2 + (size_t)o * F + k];
                p2[(size_t)t * C + o] = acc + w[D_BFC2 + o];
            }
        for (size_t i = 0; i < (size_t)T * C; i++)
            ref[(size_t)b * T * C + i] = (float)(x1[i] + g_mlp[i % C] * p2[i]);
    }
    std::vector<float> got((size_t)B * T * C);
    cuda_memcpy_d2h(got.data(), d_o, (size_t)B * T * C * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 2e-3f + 2e-3f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s B=%d T=%d: %s", tag, B, T, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0 : got[first],
                    first == SIZE_MAX ? 0 : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

static void fill_weights(std::vector<float>& w, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 0.1f);
    for (auto& v : w) v = nd(rng);
}

extern "C" int run_spec() {
    std::mt19937 rng(116);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::uniform_real_distribution<float> udc(-2.0f, 2.0f);

    // statement example shape: B=1, T=4
    {
        int B = 1, T = 4;
        std::vector<float> x((size_t)B * T * 512), c((size_t)B * 512), w(D_TOTAL);
        for (auto& v : x) v = ud(rng);
        for (auto& v : c) v = udc(rng);
        fill_weights(w, rng);
        if (!run_case(x, c, w, B, T, "tiny")) return 1;
    }
    // B=2, T=1
    {
        int B = 2, T = 1;
        std::vector<float> x((size_t)B * T * 512), c((size_t)B * 512), w(D_TOTAL);
        for (auto& v : x) v = ud(rng);
        for (auto& v : c) v = udc(rng);
        fill_weights(w, rng);
        if (!run_case(x, c, w, B, T, "single-token")) return 1;
    }
    // B=3, T=8 (multi-sample broadcast check — different mods per sample)
    {
        int B = 3, T = 8;
        std::vector<float> x((size_t)B * T * 512), c((size_t)B * 512), w(D_TOTAL);
        for (auto& v : x) v = ud(rng);
        for (auto& v : c) v = udc(rng);
        fill_weights(w, rng);
        if (!run_case(x, c, w, B, T, "multi-sample")) return 1;
    }
    // moderate B=2, T=64
    {
        int B = 2, T = 64;
        std::vector<float> x((size_t)B * T * 512), c((size_t)B * 512), w(D_TOTAL);
        for (auto& v : x) v = ud(rng);
        for (auto& v : c) v = udc(rng);
        fill_weights(w, rng);
        if (!run_case(x, c, w, B, T, "moderate")) return 1;
    }
    // perf shape B=4, T=1024 — sampled tokens
    {
        int B = 4, T = 1024;
        std::vector<float> x((size_t)B * T * 512), c((size_t)B * 512), w(D_TOTAL);
        for (auto& v : x) v = ud(rng);
        for (auto& v : c) v = udc(rng);
        fill_weights(w, rng);
        int* d_x = (int*)cuda_malloc_f((size_t)B * T * 512);
        int* d_c = (int*)cuda_malloc_f((size_t)B * 512);
        int* d_w = (int*)cuda_malloc_f(D_TOTAL);
        int* d_o = (int*)cuda_malloc_f((size_t)B * T * 512);
        cuda_memcpy_h2d(d_x, x.data(), (size_t)B * T * 512 * 4);
        cuda_memcpy_h2d(d_c, c.data(), (size_t)B * 512 * 4);
        cuda_memcpy_h2d(d_w, w.data(), (size_t)D_TOTAL * 4);
        solve((float*)d_x, (float*)d_c, (float*)d_w, (float*)d_o, B, T);
        cuda_sync();
        std::vector<float> got((size_t)B * T * 512);
        cuda_memcpy_d2h(got.data(), d_o, (size_t)B * T * 512 * 4);
        // reference on sample b=0 only, 4 sampled tokens (T^2 attention per token is fine)
        std::vector<float> ref((size_t)T * 512);
        int b = 0;
        std::vector<double> mod(3072);
        for (int j = 0; j < 3072; j++) {
            double acc = 0;
            for (int k = 0; k < 512; k++)
                acc += silu((double)c[(size_t)b * 512 + k]) *
                       (double)w[D_WADA + (size_t)j * 512 + k];
            mod[j] = acc + w[D_BADA + j];
        }
        const double* g_msa = &mod[1024];
        const double* g_mlp = &mod[2560];
        std::vector<double> xa((size_t)T * 512), x1((size_t)T * 512);
        for (size_t i = 0; i < (size_t)T * 512; i++) xa[i] = x[(size_t)b * T * 512 + i];
        std::vector<double> h((size_t)T * 512);
        for (int t = 0; t < T; t++) {
            double mean = 0;
            for (int j = 0; j < 512; j++) mean += xa[(size_t)t * 512 + j];
            mean /= 512;
            double var = 0;
            for (int j = 0; j < 512; j++) {
                double dd = xa[(size_t)t * 512 + j] - mean;
                var += dd * dd;
            }
            var /= 512;
            double rstd = 1.0 / sqrt(var + 1e-6);
            for (int j = 0; j < 512; j++)
                h[(size_t)t * 512 + j] = (xa[(size_t)t * 512 + j] - mean) * rstd *
                                         (1.0 + mod[512 + j]) + mod[j];
        }
        std::vector<double> qkv((size_t)T * 1536);
        for (int t = 0; t < T; t++)
            for (int o = 0; o < 1536; o++) {
                double acc = 0;
                for (int k = 0; k < 512; k++)
                    acc += h[(size_t)t * 512 + k] * (double)w[D_WQKV + (size_t)o * 512 + k];
                qkv[(size_t)t * 1536 + o] = acc + w[D_BQKV + o];
            }
        std::vector<double> attn((size_t)T * 512);
        for (int hd = 0; hd < 8; hd++) {
            int off = hd * 64;
            for (int m = 0; m < T; m++) {
                std::vector<double> sc(T);
                double mx = -1e30;
                for (int nn = 0; nn < T; nn++) {
                    double acc = 0;
                    for (int cc = 0; cc < 64; cc++)
                        acc += qkv[(size_t)m * 1536 + off + cc] *
                               qkv[(size_t)nn * 1536 + 512 + off + cc];
                    sc[nn] = acc * 0.125;
                    if (sc[nn] > mx) mx = sc[nn];
                }
                double L = 0;
                for (int nn = 0; nn < T; nn++) { sc[nn] = exp(sc[nn] - mx); L += sc[nn]; }
                for (int cc = 0; cc < 64; cc++) {
                    double acc = 0;
                    for (int nn = 0; nn < T; nn++)
                        acc += sc[nn] * qkv[(size_t)nn * 1536 + 1024 + off + cc];
                    attn[(size_t)m * 512 + off + cc] = acc / L;
                }
            }
        }
        std::vector<double> proj((size_t)T * 512);
        for (int t = 0; t < T; t++)
            for (int o = 0; o < 512; o++) {
                double acc = 0;
                for (int k = 0; k < 512; k++)
                    acc += attn[(size_t)t * 512 + k] * (double)w[D_WO + (size_t)o * 512 + k];
                proj[(size_t)t * 512 + o] = acc + w[D_BO + o];
            }
        for (size_t i = 0; i < (size_t)T * 512; i++)
            x1[i] = xa[i] + g_msa[i % 512] * proj[i];
        // final output for sampled tokens: need full MLP — compute h2/fc for sampled t only
        int toks[4] = {0, 341, 763, 1023};
        int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
        for (int ti = 0; ti < 4; ti++) {
            int t = toks[ti];
            double mean = 0;
            for (int j = 0; j < 512; j++) mean += x1[(size_t)t * 512 + j];
            mean /= 512;
            double var = 0;
            for (int j = 0; j < 512; j++) {
                double dd = x1[(size_t)t * 512 + j] - mean;
                var += dd * dd;
            }
            var /= 512;
            double rstd = 1.0 / sqrt(var + 1e-6);
            std::vector<double> h2(512);
            for (int j = 0; j < 512; j++)
                h2[j] = (x1[(size_t)t * 512 + j] - mean) * rstd *
                        (1.0 + mod[2048 + j]) + mod[1536 + j];
            std::vector<double> fcg(2048);
            for (int o = 0; o < 2048; o++) {
                double acc = 0;
                for (int k = 0; k < 512; k++)
                    acc += h2[k] * (double)w[D_WFC1 + (size_t)o * 512 + k];
                fcg[o] = gelu_t(acc + w[D_BFC1 + o]);
            }
            for (int o = 0; o < 512; o++) {
                double acc = 0;
                for (int k = 0; k < 2048; k++)
                    acc += fcg[k] * (double)w[D_WFC2 + (size_t)o * 2048 + k];
                double want = x1[(size_t)t * 512 + o] + g_mlp[o] * (acc + w[D_BFC2 + o]);
                float df = fabsf(got[((size_t)b * T + t) * 512 + o] - (float)want);
                if (df > 2e-3f + 2e-3f * fabsf((float)want)) {
                    if (first == SIZE_MAX) first = ((size_t)b * T + t) * 512 + o;
                    bad++; if (df > worst) worst = df;
                }
            }
        }
        bool ok = bad == 0;
        printf("%-12s B=%d T=%d (4 tokens of b0): %s", "perf-shape", B, T, ok ? "ok" : "FAIL");
        if (!ok) printf(" (bad=%d first=[%zu] worst %g)", bad, first, worst);
        printf("\n");
        cuda_free_all();
        if (!ok) return 1;
    }
    printf("dit-block: all ok\n");
    return 0;
}
