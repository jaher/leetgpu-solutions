// Spec: GRPO surrogate loss (medium)
// LeetGPU challenge 109: group-normalized advantages (POPULATION std), clipped
// surrogate min(r*A, rc*A), k3 KL penalty K = exp(d) - d - 1, output =
// -mean(L - beta*K) over B*G*S.
// Reference: CPU double. Tolerance 1e-4 + 1e-4 rel on the scalar.
// Perf: B=64, G=16, S=4096 (4.19M tokens).
// Signature: solve(rewards, log_pi, log_pi_old, log_ref, output, clip_eps, beta, B, G, S)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* rewards, const float* log_pi,
                      const float* log_pi_old, const float* log_ref,
                      float* output, float clip_eps, float beta,
                      int B, int G, int S);

static bool run_case(const std::vector<float>& R, const std::vector<float>& lpi,
                     const std::vector<float>& lpo, const std::vector<float>& lref,
                     float eps, float beta, int B, int G, int S, const char* tag) {
    int* d_R = (int*)cuda_malloc_f((size_t)B * G);
    int* d_p = (int*)cuda_malloc_f((size_t)B * G * S);
    int* d_po = (int*)cuda_malloc_f((size_t)B * G * S);
    int* d_ref = (int*)cuda_malloc_f((size_t)B * G * S);
    int* d_out = (int*)cuda_malloc_f(1);
    std::vector<float> g(1, 777.0f);
    cuda_memcpy_h2d(d_out, g.data(), 4);
    cuda_memcpy_h2d(d_R, R.data(), (size_t)B * G * 4);
    cuda_memcpy_h2d(d_p, lpi.data(), (size_t)B * G * S * 4);
    cuda_memcpy_h2d(d_po, lpo.data(), (size_t)B * G * S * 4);
    cuda_memcpy_h2d(d_ref, lref.data(), (size_t)B * G * S * 4);
    solve((float*)d_R, (float*)d_p, (float*)d_po, (float*)d_ref, (float*)d_out,
          eps, beta, B, G, S);
    cuda_sync();
    // double reference
    double total = 0.0;
    for (int b = 0; b < B; b++) {
        double mu = 0;
        for (int g = 0; g < G; g++) mu += R[(size_t)b * G + g];
        mu /= G;
        double var = 0;
        for (int g = 0; g < G; g++) {
            double d = R[(size_t)b * G + g] - mu;
            var += d * d;
        }
        double sigma = sqrt(var / G);
        std::vector<double> A(G);
        for (int g = 0; g < G; g++)
            A[g] = (R[(size_t)b * G + g] - mu) / (sigma + 1e-8);
        for (int g = 0; g < G; g++)
            for (int s = 0; s < S; s++) {
                size_t i = ((size_t)b * G + g) * S + s;
                double a = A[g];
                double r = exp((double)lpi[i] - (double)lpo[i]);
                double rc = fmin(1.0 + eps, fmax(1.0 - eps, r));
                double L = fmin(r * a, rc * a);
                double d = (double)lref[i] - (double)lpi[i];
                double K = exp(d) - d - 1.0;
                total += L - beta * K;
            }
    }
    float want = (float)(-total / ((double)B * G * S));
    std::vector<float> got(1);
    cuda_memcpy_d2h(got.data(), d_out, 4);
    float df = fabsf(got[0] - want);
    bool ok = df <= 1e-4f + 1e-4f * fabsf(want);
    printf("%-14s B=%d G=%d S=%d: got %.6f want %.6f %s", tag, B, G, S,
           got[0], want, ok ? "ok" : "FAIL");
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(109);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::normal_distribution<float> ld(0.0f, 0.05f);

    // statement example: B=1, G=2, S=2 -> -0.17563
    {
        std::vector<float> R = {10.0f, 0.0f};
        std::vector<float> lpi = {0.1f, 0.2f, -0.5f, -0.4f};
        std::vector<float> lpo(4, 0.0f), lref(4, 0.0f);
        if (!run_case(R, lpi, lpo, lref, 0.2f, 0.01f, 1, 2, 2, "example")) return 1;
    }
    // identical rewards within group: sigma = 0, A = 0/(0 + 1e-8) = 0
    {
        int B = 2, G = 4, S = 8;
        std::vector<float> R((size_t)B*G, 5.0f);
        std::vector<float> lpi((size_t)B*G*S), lpo((size_t)B*G*S), lref((size_t)B*G*S);
        for (auto& v : lpi) v = ld(rng);
        for (auto& v : lpo) v = ld(rng);
        for (auto& v : lref) v = ld(rng);
        if (!run_case(R, lpi, lpo, lref, 0.2f, 0.1f, B, G, S, "flat-rewards")) return 1;
    }
    // zero beta: pure clipped surrogate
    {
        int B = 2, G = 4, S = 16;
        std::vector<float> R((size_t)B*G), lpi((size_t)B*G*S), lpo((size_t)B*G*S), lref((size_t)B*G*S);
        for (auto& v : R) v = nd(rng);
        for (auto& v : lpi) v = 0.3f * nd(rng);
        for (auto& v : lpo) v = 0.3f * nd(rng);
        for (auto& v : lref) v = 0.3f * nd(rng);
        if (!run_case(R, lpi, lpo, lref, 0.2f, 0.0f, B, G, S, "zero-beta")) return 1;
    }
    // G=2 minimum group size
    {
        int B = 4, G = 2, S = 32;
        std::vector<float> R((size_t)B*G), lpi((size_t)B*G*S), lpo((size_t)B*G*S), lref((size_t)B*G*S);
        for (auto& v : R) v = nd(rng);
        for (auto& v : lpi) v = 0.3f * nd(rng);
        for (auto& v : lpo) v = 0.3f * nd(rng);
        for (auto& v : lref) v = 0.3f * nd(rng);
        if (!run_case(R, lpi, lpo, lref, 0.1f, 0.05f, B, G, S, "g2")) return 1;
    }
    // logit extremes within +-16
    {
        int B = 1, G = 2, S = 8;
        std::vector<float> R = {1.0f, -1.0f};
        std::vector<float> lpi((size_t)B*G*S), lpo((size_t)B*G*S), lref((size_t)B*G*S);
        for (size_t i = 0; i < lpi.size(); i++) {
            lpi[i] = (i % 2 == 0) ? 16.0f : -16.0f;
            lpo[i] = 0.0f;
            lref[i] = (i % 4 < 2) ? 16.0f : -16.0f;
        }
        if (!run_case(R, lpi, lpo, lref, 0.2f, 0.01f, B, G, S, "logit-extreme")) return 1;
    }
    // moderate: B=8, G=8, S=128
    {
        int B = 8, G = 8, S = 128;
        std::vector<float> R((size_t)B*G), lpi((size_t)B*G*S), lpo((size_t)B*G*S), lref((size_t)B*G*S);
        for (auto& v : R) v = nd(rng);
        for (auto& v : lpi) v = 0.2f * nd(rng);
        for (auto& v : lpo) v = 0.2f * nd(rng);
        for (auto& v : lref) v = 0.2f * nd(rng);
        if (!run_case(R, lpi, lpo, lref, 0.2f, 0.04f, B, G, S, "moderate")) return 1;
    }
    // perf shape B=64, G=16, S=4096
    {
        int B = 64, G = 16, S = 4096;
        std::vector<float> R((size_t)B*G), lpi((size_t)B*G*S), lpo((size_t)B*G*S), lref((size_t)B*G*S);
        for (auto& v : R) v = nd(rng);
        for (auto& v : lpi) v = ld(rng);
        for (auto& v : lpo) v = ld(rng);
        for (auto& v : lref) v = ld(rng);
        if (!run_case(R, lpi, lpo, lref, 0.2f, 0.01f, B, G, S, "perf-shape")) return 1;
    }
    printf("grpo-surrogate-loss: all ok\n");
    return 0;
}
