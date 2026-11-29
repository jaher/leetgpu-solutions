// Spec: PPO clipped surrogate loss (medium)
// LeetGPU challenge 107: L = min(r*A, clip(r)*A), output = -mean over B*S.
// r = exp(logpi - logpi_old), clip to [1-eps, 1+eps].
// Reference: CPU double with exp (per-element math is fp32-class; the SUM is
// where precision matters — fp64 reference + fp64 kernel accumulation).
// Tolerance 1e-4 + 1e-4 rel on the scalar.
// Perf: B=256, S=16384 (4.19M elements).
// Signature: solve(advantages, log_pi, log_pi_old, output, clip_eps, B, S)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* advantages, const float* log_pi,
                      const float* log_pi_old, float* output, float clip_eps,
                      int B, int S);

static bool run_case(const std::vector<float>& adv, const std::vector<float>& lpi,
                     const std::vector<float>& lpio, float eps, int B, int S,
                     const char* tag) {
    int* d_a = (int*)cuda_malloc_f((size_t)B * S);
    int* d_p = (int*)cuda_malloc_f((size_t)B * S);
    int* d_po = (int*)cuda_malloc_f((size_t)B * S);
    int* d_out = (int*)cuda_malloc_f(1);
    std::vector<float> g(1, 777.0f);
    cuda_memcpy_h2d(d_out, g.data(), 4);
    cuda_memcpy_h2d(d_a, adv.data(), (size_t)B * S * 4);
    cuda_memcpy_h2d(d_p, lpi.data(), (size_t)B * S * 4);
    cuda_memcpy_h2d(d_po, lpio.data(), (size_t)B * S * 4);
    solve((float*)d_a, (float*)d_p, (float*)d_po, (float*)d_out, eps, B, S);
    cuda_sync();
    double sum = 0.0;
    for (int i = 0; i < B * S; i++) {
        double a = adv[i];
        double r = exp((double)lpi[i] - (double)lpio[i]);
        double rc = fmin(1.0 + eps, fmax(1.0 - eps, r));
        double L = fmin(r * a, rc * a);
        sum += L;
    }
    float want = (float)(-sum / ((double)B * S));
    std::vector<float> got(1);
    cuda_memcpy_d2h(got.data(), d_out, 4);
    float df = fabsf(got[0] - want);
    bool ok = df <= 1e-4f + 1e-4f * fabsf(want);
    printf("%-14s B=%d S=%d eps=%.2f: got %.6f want %.6f %s", tag, B, S, eps,
           got[0], want, ok ? "ok" : "FAIL");
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(107);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // statement example: B=1, S=4, eps=0.2 -> 0.075
    {
        std::vector<float> adv = {1.0f, -2.0f, 3.0f, -4.0f};
        std::vector<float> lpi = {log(1.3f), log(0.7f), log(1.1f), log(0.8f)};
        std::vector<float> lpio = {0, 0, 0, 0};
        if (!run_case(adv, lpi, lpio, 0.2f, 1, 4, "example")) return 1;
    }
    // zero clip: r clamps to exactly 1 -> L = min(r*A, A)
    {
        int B = 2, S = 8;
        std::vector<float> adv((size_t)B*S), lpi((size_t)B*S), lpio((size_t)B*S, 0.0f);
        std::normal_distribution<float> ad(0.0f, 3.0f);
        std::normal_distribution<float> ld(0.0f, 0.5f);
        for (auto& v : adv) v = ad(rng);
        for (auto& v : lpi) v = ld(rng);
        if (!run_case(adv, lpi, lpio, 0.0f, B, S, "zero-clip")) return 1;
    }
    // large log-ratio (near the +-16 statement bound — exp overflow territory)
    {
        int B = 1, S = 16;
        std::vector<float> adv((size_t)B*S), lpi((size_t)B*S), lpio((size_t)B*S);
        for (int i = 0; i < B * S; i++) {
            adv[i] = nd(rng);
            lpi[i] = (i % 2 == 0) ? 16.0f : -16.0f;
            lpio[i] = (i % 2 == 0) ? -16.0f : 16.0f;
        }
        if (!run_case(adv, lpi, lpio, 0.2f, B, S, "logit-extreme")) return 1;
    }
    // all-negative advantages (min picks the LESS negative — unclipped side)
    {
        int B = 2, S = 32;
        std::vector<float> adv((size_t)B*S, -1.0f), lpi((size_t)B*S), lpio((size_t)B*S, 0.0f);
        std::normal_distribution<float> ld(0.0f, 1.0f);
        for (auto& v : lpi) v = ld(rng);
        if (!run_case(adv, lpi, lpio, 0.2f, B, S, "neg-adv")) return 1;
    }
    // moderate: B=8, S=128
    {
        int B = 8, S = 128;
        std::vector<float> adv((size_t)B*S), lpi((size_t)B*S), lpio((size_t)B*S);
        for (auto& v : adv) v = nd(rng);
        for (auto& v : lpi) v = 0.3f * nd(rng);
        for (auto& v : lpio) v = 0.3f * nd(rng);
        if (!run_case(adv, lpi, lpio, 0.1f, B, S, "moderate")) return 1;
    }
    // perf shape B=256, S=16384
    {
        int B = 256, S = 16384;
        std::vector<float> adv((size_t)B*S), lpi((size_t)B*S), lpio((size_t)B*S);
        std::normal_distribution<float> ad(0.0f, 1.0f);
        std::normal_distribution<float> ld(0.0f, 0.05f);
        for (auto& v : adv) v = ad(rng);
        for (auto& v : lpi) v = ld(rng);
        for (auto& v : lpio) v = ld(rng);
        if (!run_case(adv, lpi, lpio, 0.2f, B, S, "perf-shape")) return 1;
    }
    printf("ppo-clipped-surrogate-loss: all ok\n");
    return 0;
}
