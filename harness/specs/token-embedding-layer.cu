// Spec: Token Embedding Layer (medium)
// LeetGPU challenge 106: out[b,t,:] = LayerNorm(tok_emb[tok_ids[b,t]] +
// pos_emb[pos_ids[t]]) * gamma + beta; LayerNorm biased var over D.
// tol 1e-4. Perf: B=32, T=512, V=30000, P=2048, D=768.
// Signature: solve(const int* token_ids, const int* position_ids,
//                  const float* token_embeddings,
//                  const float* position_embeddings, const float* gamma,
//                  const float* beta, float* output, int B, int T, int V,
//                  int P, int D, float eps)
#include "../spec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const int* token_ids, const int* position_ids, const float* token_embeddings,
                      const float* position_embeddings, const float* gamma, const float* beta,
                      float* output, int B, int T, int V, int P, int D, float eps);

namespace {

struct Case {
    int B, T, V, P, D;
    unsigned seed;
    bool handmade;
    std::vector<int> tids;
    std::vector<int> pids;
    std::vector<float> te, pe, gm, bt;
};

void reference(const std::vector<int>& tids, const std::vector<int>& pids,
               const std::vector<float>& te, const std::vector<float>& pe,
               const std::vector<float>& gm, const std::vector<float>& bt,
               std::vector<float>& out, int B, int T, int D, float eps) {
    out.assign((size_t)B * T * D, 0.0f);
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++) {
            int tok = tids[b * T + t], pos = pids[t];
            double s = 0, ss = 0;
            std::vector<float> summed(D);
            for (int d = 0; d < D; d++) {
                summed[d] = te[(size_t)tok * D + d] + pe[(size_t)pos * D + d];
                s += summed[d];
                ss += (double)summed[d] * summed[d];
            }
            float mean = (float)(s / D);
            float var = (float)(ss / D) - mean * mean;
            float inv = 1.0f / std::sqrt(var + eps);
            for (int d = 0; d < D; d++)
                out[((size_t)b * T + t) * D + d] =
                    (summed[d] - mean) * inv * gm[d] + bt[d];
        }
}

bool check_case(const Case& c, std::string& detail) {
    int B = c.B, T = c.T, V = c.V, P = c.P, D = c.D;
    size_t nbt = (size_t)B * T, nte = (size_t)V * D, npe = (size_t)P * D;
    std::vector<int> tids = c.tids, pids = c.pids;
    std::vector<float> te = c.te, pe = c.pe, gm = c.gm, bt = c.bt;
    if (!c.handmade) {
        std::mt19937 rng(c.seed);
        std::uniform_int_distribution<int> ut(0, V - 1), up(0, P - 1);
        std::uniform_real_distribution<float> ue(-0.3f, 0.3f), ug(0.5f, 1.5f),
            ub(-0.5f, 0.5f);
        tids.resize(nbt);
        pids.resize(T);
        te.resize(nte);
        pe.resize(npe);
        gm.resize(D);
        bt.resize(D);
        for (auto& v : tids) v = ut(rng);
        for (auto& v : pids) v = up(rng);
        for (auto& v : te) v = ue(rng);
        for (auto& v : pe) v = ue(rng);
        for (auto& v : gm) v = ug(rng);
        for (auto& v : bt) v = ub(rng);
    }
    size_t no = nbt * D;
    int* dT = (int*)cuda_malloc_i(tids.size());
    int* dP2 = (int*)cuda_malloc_i(pids.size());
    float* dTE = cuda_malloc_f(nte);
    float* dPE = cuda_malloc_f(npe);
    float* dG = cuda_malloc_f(D);
    float* dB = cuda_malloc_f(D);
    float* dO = cuda_malloc_f(no);
    upload_i(dT, tids);
    upload_i(dP2, pids);
    upload_f(dTE, te);
    upload_f(dPE, pe);
    upload_f(dG, gm);
    upload_f(dB, bt);

    solve(dT, dP2, dTE, dPE, dG, dB, dO, B, T, V, P, D, 1e-5f);
    cuda_sync();

    std::vector<float> href, got(no);
    reference(tids, pids, te, pe, gm, bt, href, B, T, D, 1e-5f);
    cuda_memcpy_d2h(got.data(), dO, no * sizeof(float));
    bool ok = compare_f(dO, href.data(), no, 1e-4f, 1e-4f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    std::vector<Case> cases;
    // handmade example
    cases.push_back({1, 2, 3, 2, 4, 0, true,
                     {2, 0},
                     {0, 1},
                     {1, 2, 3, 4, 0, 1, 0, -1, 2, 0, -2, 0},
                     {0, 0, 0, 0, 1, 0, -1, 0},
                     {1, 1, 1, 1},
                     {0, 0, 0, 0}});
    // tiny single token
    cases.push_back({1, 1, 1, 1, 4, 0, true,
                     {0},
                     {0},
                     {1, 2, 3, 4},
                     {0.5f, -0.5f, 1.0f, -1.0f},
                     {1, 1, 1, 1},
                     {0, 0, 0, 0}});
    // random cases (upstream list)
    cases.push_back({8, 64, 256, 128, 64, 1, false, {}, {}, {}, {}, {}, {}});
    cases.push_back({3, 17, 100, 33, 48, 2, false, {}, {}, {}, {}, {}, {}});
    cases.push_back({5, 100, 1000, 255, 192, 3, false, {}, {}, {}, {}, {}, {}});
    cases.push_back({4, 128, 2048, 512, 256, 4, false, {}, {}, {}, {}, {}, {}});
    // perf shape as correctness
    cases.push_back({32, 512, 30000, 2048, 768, 5, false, {}, {}, {}, {}, {}, {}});

    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            fprintf(stderr, "tok-emb B=%d T=%d D=%d: %s\n", c.B, c.T, c.D, detail.c_str());
            return 1;
        }
    }
    return 0;
}
