// Spec: Speculative Decoding Verification (medium)
// LeetGPU challenge 87: per batch, walk draft tokens with accept prob
// min(1, q/p); on first rejection resample from clamp(target-draft,0)
// normalized (uniform fallback if sum 0) via searchsorted-left of the CDF
// with uniform_samples[b,T]; if all T accepted, bonus token from
// cumsum(target_probs[b,T-1]). output_tokens prefilled 0; unreached
// positions stay 0. Integer output — exact match required.
// Data generation mirrors upstream: sparse probs (K=64 active tokens per
// position, random weights summing to 1), draft tokens sampled from active
// set, plus accept-all (target==draft, alpha=1) and reject-first (alpha
// forced small, uniform=0.99) edge cases.
// Perf: B=64, T=8, V=32768.
// Signature: solve(const int* draft_tokens, const float* draft_probs,
//                  const float* target_probs, const float* uniform_samples,
//                  int* output_tokens, int B, int T, int V)
#include "../spec.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const int* draft_tokens, const float* draft_probs,
                      const float* target_probs, const float* uniform_samples,
                      int* output_tokens, int B, int T, int V);

namespace {

struct Case {
    int B, T, V;
    int kind;  // 0 = mixed sparse, 1 = accept-all, 2 = reject-first
    unsigned seed;
};

// sparse probs: K active tokens per (b,i) position with weights summing to 1
void make_sparse_probs(std::vector<float>& probs, std::vector<std::vector<int>>& idxs,
                       int B, int T, int V, int K, std::mt19937& rng) {
    probs.assign((size_t)B * T * V, 0.0f);
    idxs.assign((size_t)B * T, {});
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (int b = 0; b < B; b++) {
        for (int i = 0; i < T; i++) {
            int flat = b * T + i;
            // K distinct token indices (partial Fisher-Yates over 0..V-1)
            std::vector<int> perm(V);
            for (int v = 0; v < V; v++) perm[v] = v;
            int kk = std::min(K, V);
            for (int k = 0; k < kk; k++) {
                int j = k + (int)(rng() % (unsigned)(V - k));
                std::swap(perm[k], perm[j]);
            }
            float wsum = 0.0f;
            std::vector<float> w(kk);
            for (int k = 0; k < kk; k++) {
                w[k] = u01(rng);
                wsum += w[k];
            }
            for (int k = 0; k < kk; k++) {
                idxs[flat].push_back(perm[k]);
                probs[((size_t)b * T + i) * V + perm[k]] = w[k] / wsum;
            }
        }
    }
}

// sample draft token from the active set, weighted by draft_probs
void sample_draft_tokens(const std::vector<float>& dp, const std::vector<std::vector<int>>& idxs,
                         std::vector<int>& dtoks, int B, int T, int V, std::mt19937& rng) {
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    dtoks.assign((size_t)B * T, 0);
    for (int b = 0; b < B; b++) {
        for (int i = 0; i < T; i++) {
            const auto& act = idxs[b * T + i];
            float r = u01(rng);
            float acc = 0.0f;
            int chosen = act.back();
            for (size_t k = 0; k < act.size(); k++) {
                acc += dp[((size_t)b * T + i) * V + act[k]];
                if (acc >= r) {
                    chosen = act[k];
                    break;
                }
            }
            dtoks[b * T + i] = chosen;
        }
    }
}

// CPU reference mirroring reference_impl exactly
void reference(const std::vector<int>& dt, const std::vector<float>& dp,
               const std::vector<float>& tp, const std::vector<float>& us,
               std::vector<int>& out, int B, int T, int V) {
    out.assign((size_t)B * (T + 1), 0);
    for (int b = 0; b < B; b++) {
        bool rejected = false;
        for (int i = 0; i < T; i++) {
            int tok = dt[(size_t)b * T + i];
            float p = dp[((size_t)b * T + i) * V + tok];
            float q = tp[((size_t)b * T + i) * V + tok];
            float alpha = std::min(1.0, (double)(q / p));
            if (us[(size_t)b * (T + 1) + i] < alpha) {
                out[(size_t)b * (T + 1) + i] = tok;
            } else {
                rejected = true;
                // adjusted = clamp(target - draft, 0); normalize or uniform
                float total = 0.0f;
                for (int v = 0; v < V; v++) {
                    float d = tp[((size_t)b * T + i) * V + v] - dp[((size_t)b * T + i) * V + v];
                    if (d > 0.0f) total += d;
                }
                float r = us[(size_t)b * (T + 1) + T];
                int new_tok = V - 1;
                if (total > 0.0f) {
                    // searchsorted-left over cumsum(adjusted/total): first v
                    // with cdf[v] >= r; cdf[v] = cumsum(adjusted)/total
                    float acc = 0.0f;
                    bool found = false;
                    for (int v = 0; v < V; v++) {
                        float d = tp[((size_t)b * T + i) * V + v] - dp[((size_t)b * T + i) * V + v];
                        if (d < 0.0f) d = 0.0f;
                        acc += d;
                        if (acc / total >= r) {
                            new_tok = v;
                            found = true;
                            break;
                        }
                    }
                    (void)found;
                } else {
                    // uniform: cdf[v] = (v+1)/V; first v with (v+1)/V >= r
                    float fv = std::ceil((double)r * V - 1.0);
                    new_tok = (fv < 0.0f) ? 0 : ((fv > V - 1) ? V - 1 : (int)fv);
                }
                out[(size_t)b * (T + 1) + i] = std::min(new_tok, V - 1);
                break;
            }
        }
        if (!rejected) {
            // bonus from cumsum(target_probs[b, T-1])
            float acc = 0.0f;
            int bonus = V - 1;
            float r = us[(size_t)b * (T + 1) + T];
            for (int v = 0; v < V; v++) {
                acc += tp[((size_t)b * T + (T - 1)) * V + v];
                if (acc >= r) {
                    bonus = v;
                    break;
                }
            }
            out[(size_t)b * (T + 1) + T] = std::min(bonus, V - 1);
        }
    }
}

bool check_case(const Case& c, std::string& detail) {
    int B = c.B, T = c.T, V = c.V;
    std::mt19937 rng(c.seed);
    int K = std::min(64, V);
    size_t ndp = (size_t)B * T * V;
    std::vector<float> dp, tp;
    std::vector<std::vector<int>> didx, tidx;
    std::vector<int> dt, us_sel_dummy;
    std::vector<float> us((size_t)B * (T + 1), 0.0f);

    if (c.kind == 1) {
        // accept-all: target == draft, uniform acceptance samples all 0
        make_sparse_probs(dp, didx, B, T, V, K, rng);
        tp = dp;
        sample_draft_tokens(dp, didx, dt, B, T, V, rng);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        for (int b = 0; b < B; b++) us[(size_t)b * (T + 1) + T] = u01(rng);
    } else if (c.kind == 2) {
        // reject-first: dense softmax-ish probs; force alpha small at i=0
        // and uniform[b,0]=0.99. Emulate: dense random probs normalized.
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        dp.assign(ndp, 0.0f);
        tp.assign(ndp, 0.0f);
        std::vector<float> acc(B * T, 0.0f), tacc(B * T, 0.0f);
        for (size_t j = 0; j < ndp; j++) {
            dp[j] = u01(rng);
            acc[j / V] += dp[j];
            tp[j] = u01(rng);
            tacc[j / V] += tp[j];
        }
        for (size_t j = 0; j < ndp; j++) {
            dp[j] /= acc[j / V];
            tp[j] /= tacc[j / V];
        }
        // draft token: argmax-ish sample from draft probs at i=0 forced high
        dt.assign((size_t)B * T, 0);
        for (int b = 0; b < B; b++) {
            for (int i = 0; i < T; i++) {
                float r = u01(rng), acc2 = 0.0f;
                int chosen = V - 1;
                for (int v = 0; v < V; v++) {
                    acc2 += dp[((size_t)b * T + i) * V + v];
                    if (acc2 >= r) {
                        chosen = v;
                        break;
                    }
                }
                dt[(size_t)b * T + i] = chosen;
            }
            // force position 0: draft_probs[b,0,tok]=0.9 renormalized;
            // target_probs[b,0]=1/V
            int tok = dt[(size_t)b * T + 0];
            float tiny = 0.1f / std::max(V - 1, 1);
            float dsum = 0.0f;
            for (int v = 0; v < V; v++) {
                dp[((size_t)b * T + 0) * V + v] = (v == tok) ? 0.9f : tiny;
                dsum += dp[((size_t)b * T + 0) * V + v];
            }
            for (int v = 0; v < V; v++) dp[((size_t)b * T + 0) * V + v] /= dsum;
            for (int v = 0; v < V; v++) tp[((size_t)b * T + 0) * V + v] = 1.0f / V;
            us[(size_t)b * (T + 1) + 0] = 0.99f;
            for (int i = 1; i <= T; i++) us[(size_t)b * (T + 1) + i] = u01(rng);
        }
    } else {
        // mixed sparse: alpha = q/p with both sparse; some accept, some reject
        make_sparse_probs(dp, didx, B, T, V, K, rng);
        make_sparse_probs(tp, tidx, B, T, V, K, rng);
        sample_draft_tokens(dp, didx, dt, B, T, V, rng);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        for (size_t j = 0; j < us.size(); j++) us[j] = u01(rng);
    }

    // upload and run
    int* d_dt = (int*)cuda_malloc_i(dt.size());
    float* d_dp = cuda_malloc_f(ndp);
    float* d_tp = cuda_malloc_f(ndp);
    float* d_us = cuda_malloc_f(us.size());
    int* d_out = (int*)cuda_malloc_i((size_t)B * (T + 1));
    upload_i(d_dt, dt);
    upload_f(d_dp, dp);
    upload_f(d_tp, tp);
    upload_f(d_us, us);

    solve(d_dt, d_dp, d_tp, d_us, d_out, B, T, V);
    cuda_sync();

    std::vector<int> href, got((size_t)B * (T + 1));
    reference(dt, dp, tp, us, href, B, T, V);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)B * (T + 1) * sizeof(int));

    bool ok = true;
    for (size_t j = 0; j < href.size(); j++) {
        if (href[j] != got[j]) {
            char buf[512];
            int b = (int)(j / (T + 1));
            int pos = (int)(j % (T + 1));
            snprintf(buf, sizeof(buf), "out[b=%d,pos=%d]: got %d want %d", b, pos, got[j],
                     href[j]);
            detail = buf;
            ok = false;
            break;
        }
    }
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    const Case cases[] = {
        // upstream functional tests
        {1, 1, 4, 2, 1},      // reject-first edge
        {1, 1, 4, 1, 2},      // accept-all edge (bonus token)
        {1, 2, 8, 2, 3},      // T=2, first rejected
        {2, 4, 8, 1, 4},      // T=4 all accepted
        {4, 4, 16, 2, 5},     // forced rejection at pos 0
        {4, 8, 64, 0, 10},    // mixed acceptance, power-of-2 vocab
        {8, 8, 256, 0, 20},   // larger vocab
        {4, 6, 30, 0, 30},    // non-power-of-2 vocab
        {8, 8, 128, 1, 40},   // all accept (bonus sampling)
        {16, 8, 1000, 0, 50}, // realistic small batch
        // handmade example from the upstream docstring
        {1, 3, 4, 0, 7},
    };
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            fprintf(stderr, "spec-decode B=%d T=%d V=%d kind=%d: %s\n", c.B, c.T, c.V, c.kind,
                    detail.c_str());
            return 1;
        }
    }
    return 0;
}
