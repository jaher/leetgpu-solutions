// Spec: DPO sequence loss (medium)
// LeetGPU challenge 108: z = beta*((l+ - l-) - (l+ref - l-ref));
// output = mean(softplus(-z)), stable form.
// Reference: CPU double with the same stable softplus split.
// Tolerance 1e-5 + 1e-5 rel on the scalar (B up to 65536, fp64 accumulation).
// Perf: B=65536.
// Signature: solve(chosen_logps, rejected_logps, chosen_ref_logps,
//                  rejected_ref_logps, output, beta, B)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* chosen_logps, const float* rejected_logps,
                      const float* chosen_ref_logps, const float* rejected_ref_logps,
                      float* output, float beta, int B);

static bool run_case(const std::vector<float>& clp, const std::vector<float>& rlp,
                     const std::vector<float>& clr, const std::vector<float>& rlr,
                     float beta, int B, const char* tag) {
    int* d_c = (int*)cuda_malloc_f(B);
    int* d_r = (int*)cuda_malloc_f(B);
    int* d_cr = (int*)cuda_malloc_f(B);
    int* d_rr = (int*)cuda_malloc_f(B);
    int* d_out = (int*)cuda_malloc_f(1);
    std::vector<float> g(1, 777.0f);
    cuda_memcpy_h2d(d_out, g.data(), 4);
    cuda_memcpy_h2d(d_c, clp.data(), B * 4);
    cuda_memcpy_h2d(d_r, rlp.data(), B * 4);
    cuda_memcpy_h2d(d_cr, clr.data(), B * 4);
    cuda_memcpy_h2d(d_rr, rlr.data(), B * 4);
    solve((float*)d_c, (float*)d_r, (float*)d_cr, (float*)d_rr, (float*)d_out, beta, B);
    cuda_sync();
    double sum = 0.0;
    for (int i = 0; i < B; i++) {
        double dpi = (double)clp[i] - (double)rlp[i];
        double dref = (double)clr[i] - (double)rlr[i];
        double z = (double)beta * (dpi - dref);
        double sp = (z >= 0.0) ? log1p(exp(-z)) : (-z + log1p(exp(z)));
        sum += sp;
    }
    float want = (float)(sum / (double)B);
    std::vector<float> got(1);
    cuda_memcpy_d2h(got.data(), d_out, 4);
    float df = fabsf(got[0] - want);
    bool ok = df <= 1e-5f + 1e-5f * fabsf(want);
    printf("%-14s B=%d beta=%.2f: got %.7f want %.7f %s", tag, B, beta,
           got[0], want, ok ? "ok" : "FAIL");
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(108);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // statement example: B=4, beta=0.1 -> 0.67002
    {
        std::vector<float> clp = {0.0f, 1.0f, -1.0f, 2.0f};
        std::vector<float> z(4, 0.0f);
        if (!run_case(clp, z, z, z, 0.1f, 4, "example")) return 1;
    }
    // z = 0 exactly: softplus(0) = log(2) = 0.6931472
    {
        std::vector<float> z(8, 0.0f);
        if (!run_case(z, z, z, z, 0.5f, 8, "z-zero")) return 1;
    }
    // extreme positive z (softplus(-z) -> 0; stability check)
    {
        std::vector<float> clp(8), rlp(8, 0.0f), z(8, 0.0f), z2(8, 0.0f);
        for (int i = 0; i < 8; i++) clp[i] = 500.0f + i;   // sequence logps can be huge
        if (!run_case(clp, rlp, z, z2, 1.0f, 8, "z-huge")) return 1;
    }
    // extreme negative z (softplus(-z) -> -z; the branch that overflows naive exp)
    {
        std::vector<float> clp(8), rlp(8, 0.0f), z(8, 0.0f), z2(8, 0.0f);
        for (int i = 0; i < 8; i++) clp[i] = -500.0f - i;
        if (!run_case(clp, rlp, z, z2, 1.0f, 8, "z-tiny")) return 1;
    }
    // nonzero reference margins
    {
        int B = 64;
        std::vector<float> clp(B), rlp(B), clr(B), rlr(B);
        for (auto& v : clp) v = nd(rng);
        for (auto& v : rlp) v = nd(rng);
        for (auto& v : clr) v = nd(rng);
        for (auto& v : rlr) v = nd(rng);
        if (!run_case(clp, rlp, clr, rlr, 0.1f, B, "ref-margins")) return 1;
    }
    // moderate: B=4096
    {
        int B = 4096;
        std::vector<float> clp(B), rlp(B), clr(B), rlr(B);
        for (auto& v : clp) v = 5.0f * nd(rng);
        for (auto& v : rlp) v = 5.0f * nd(rng);
        for (auto& v : clr) v = 5.0f * nd(rng);
        for (auto& v : rlr) v = 5.0f * nd(rng);
        if (!run_case(clp, rlp, clr, rlr, 0.1f, B, "moderate")) return 1;
    }
    // perf shape B=65536
    {
        int B = 65536;
        std::vector<float> clp(B), rlp(B), clr(B), rlr(B);
        for (auto& v : clp) v = nd(rng);
        for (auto& v : rlp) v = nd(rng);
        for (auto& v : clr) v = nd(rng);
        for (auto& v : rlr) v = nd(rng);
        if (!run_case(clp, rlp, clr, rlr, 0.1f, B, "perf-shape")) return 1;
    }
    printf("dpo-sequence-loss: all ok\n");
    return 0;
}
