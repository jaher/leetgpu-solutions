// Spec: Min-P Sampling (medium)
// LeetGPU challenge 104: per row, e = exp(logits - max); keep e >= min_p;
// probs = masked_e / sum(masked_e) (masked entries are 0 in the output).
// tol 1e-5. Perf: B=64, V=128000.
// Signature: solve(const float* logits, float* probs, float min_p,
//                  int B, int V)
#include "../spec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* logits, float* probs, float min_p, int B, int V);

namespace {

struct Case {
    int B, V;
    float min_p;
    unsigned seed;
    bool handmade;
    std::vector<float> hl;
};

void reference(const std::vector<float>& in, std::vector<float>& out, int B, int V,
               float min_p) {
    out.assign((size_t)B * V, 0.0f);
    for (int b = 0; b < B; b++) {
        const float* row = &in[(size_t)b * V];
        float m = -INFINITY;
        for (int v = 0; v < V; v++) m = std::max(m, row[v]);
        float denom = 0.0f;
        std::vector<float> e(V);
        for (int v = 0; v < V; v++) {
            e[v] = std::exp(row[v] - m);
            if (e[v] < min_p) e[v] = 0.0f;
            denom += e[v];
        }
        for (int v = 0; v < V; v++) out[(size_t)b * V + v] = e[v] / denom;
    }
}

bool check_case(const Case& c, std::string& detail) {
    int B = c.B, V = c.V;
    size_t n = (size_t)B * V;
    std::vector<float> in = c.hl;
    if (!c.handmade) {
        std::mt19937 rng(c.seed);
        std::normal_distribution<float> nd(0.0f, 2.0f);
        in.resize(n);
        for (auto& v : in) v = nd(rng);
    }
    float* dL = cuda_malloc_f(n);
    float* dP = cuda_malloc_f(n);
    upload_f(dL, in);
    solve(dL, dP, c.min_p, B, V);
    cuda_sync();
    std::vector<float> href, got(n);
    reference(in, href, B, V, c.min_p);
    cuda_memcpy_d2h(got.data(), dP, n * sizeof(float));
    bool ok = compare_f(dP, href.data(), n, 1e-5f, 1e-5f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    std::vector<Case> cases = {
        {1, 3, 0.05f, 0, true, {}},
        {1, 4, 0.5f, 0, true, {}},   // tied maxima
        {2, 5, 0.0f, 0, true, {}},   // min_p=0: plain softmax
        {3, 6, 0.99f, 0, true, {}},  // near-1: only max survives
        {2, 8, 0.1f, 0, true, {}},   // all-zero logits
        {4, 128, 0.1f, 0, false, {}},
        {8, 255, 0.05f, 1, false, {}},
        {4, 1024, 0.05f, 2, false, {}}, // peaked (seeded below)
        {16, 32000, 0.1f, 3, false, {}},
        {64, 4096, 0.02f, 4, false, {}},
        {64, 128000, 0.05f, 42, false, {}}, // perf shape as correctness too
    };
    // peaked distribution: mostly -5 with a few spikes
    {
        Case& c = cases[7];
        c.hl.assign((size_t)c.B * c.V, -5.0f);
        c.hl[17] = 10.0f;
        c.hl[99] = 9.5f;
        c.hl[(size_t)1 * c.V + 3] = 8.0f;
        c.hl[(size_t)2 * c.V + 500] = 7.0f;
        c.hl[(size_t)3 * c.V + 1000] = 12.0f;
        c.hl[(size_t)3 * c.V + 0] = 11.0f;
    }
    // handmade rows
    {
        std::vector<float>& l = cases[0].hl;
        l = {1.0f, 2.0f, 3.0f};
    }
    {
        std::vector<float>& l = cases[1].hl;
        l = {3.0f, 3.0f, 1.0f, -2.0f};
    }
    {
        std::vector<float>& l = cases[2].hl;
        l = {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    }
    {
        std::vector<float>& l = cases[3].hl;
        l = {0.0f, 1.0f, 5.0f, 2.0f, 3.0f, -1.0f, 10.0f, -10.0f, 0.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    }
    {
        std::vector<float>& l = cases[4].hl;
        l.assign(16, 0.0f);
    }
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            fprintf(stderr, "min-p B=%d V=%d mp=%g: %s\n", c.B, c.V, c.min_p, detail.c_str());
            return 1;
        }
    }
    return 0;
}
