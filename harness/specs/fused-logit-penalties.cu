// Spec: Fused Logit Penalties (medium)
// LeetGPU challenge 121: per-request repetition/frequency/presence penalties over a
// B x V logit matrix. Repetition (multiplicative, sign-asymmetric) applies to tokens
// seen in prompt OR generated; frequency (-f*count) and presence (-p if count>0) key
// off generated counts only. Applied in that order. -1 = padding, ignored.
// Exact float equality would be brittle across penalty orders; tolerance 1e-5.
// Perf: B=256, V=128256, P=1024, G=512.
// Signature: solve(logits, prompt_tokens, output_tokens, presence_penalty,
//                  frequency_penalty, repetition_penalty, output, B, V, P, G)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* logits, const int* prompt_tokens, const int* output_tokens,
                      const float* presence_penalty, const float* frequency_penalty,
                      const float* repetition_penalty, float* output, int B, int V, int P, int G);

static bool run_case(const std::vector<float>& logits, const std::vector<int>& prompt,
                     const std::vector<int>& gen, const std::vector<float>& pres,
                     const std::vector<float>& freq, const std::vector<float>& rep,
                     int B, int V, int P, int G, const char* tag) {
    int* d_logits = (int*)cuda_malloc_f((size_t)B * V);
    int* d_prompt = cuda_malloc_i((size_t)B * P);
    int* d_gen = cuda_malloc_i((size_t)B * G);
    int* d_pres = (int*)cuda_malloc_f(B);
    int* d_freq = (int*)cuda_malloc_f(B);
    int* d_rep = (int*)cuda_malloc_f(B);
    int* d_out = (int*)cuda_malloc_f((size_t)B * V);
    cuda_memcpy_h2d(d_logits, logits.data(), (size_t)B * V * 4);
    cuda_memcpy_h2d(d_prompt, prompt.data(), (size_t)B * P * 4);
    cuda_memcpy_h2d(d_gen, gen.data(), (size_t)B * G * 4);
    cuda_memcpy_h2d(d_pres, pres.data(), B * 4);
    cuda_memcpy_h2d(d_freq, freq.data(), B * 4);
    cuda_memcpy_h2d(d_rep, rep.data(), B * 4);

    solve((float*)d_logits, (int*)d_prompt, (int*)d_gen, (float*)d_pres, (float*)d_freq,
          (float*)d_rep, (float*)d_out, B, V, P, G);
    cuda_sync();

    // reference
    std::vector<float> ref((size_t)B * V);
    for (int b = 0; b < B; b++) {
        std::vector<int> cnt(V, 0);
        std::vector<char> seen(V, 0);
        for (int t = 0; t < P; t++) {
            int tok = prompt[(size_t)b * P + t];
            if (tok >= 0) seen[tok] = 1;
        }
        for (int t = 0; t < G; t++) {
            int tok = gen[(size_t)b * G + t];
            if (tok >= 0) { cnt[tok]++; seen[tok] = 1; }
        }
        float p = pres[b], f = freq[b], r = rep[b];
        for (int v = 0; v < V; v++) {
            float z = logits[(size_t)b * V + v];
            if (seen[v]) z = (z > 0.0f) ? z / r : z * r;
            if (cnt[v] > 0) { z -= f * (float)cnt[v]; z -= p; }
            ref[(size_t)b * V + v] = z;
        }
    }

    std::vector<float> got((size_t)B * V);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)B * V * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float d = fabsf(got[i] - ref[i]);
        if (d > 1e-5f) { if (first == SIZE_MAX) first = i; bad++; if (d > worst) worst = d; }
    }
    bool ok = bad == 0;
    printf("%-16s B=%d V=%d P=%d G=%d: %s", tag, B, V, P, G, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first], first == SIZE_MAX ? 0.f : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> ldist(-50.0f, 50.0f);
    std::uniform_real_distribution<float> pdist(0.0f, 2.0f);
    std::uniform_real_distribution<float> rdist(0.5f, 2.0f);

    // example from the statement: hand-computed, includes negative-logit multiply,
    // positive-logit divide + both additive penalties, repetition=1.0 no-op
    {
        std::vector<float> logits = {1.0f, -2.0f, 3.0f, 0.5f, 0.0f, -1.0f,
                                     2.0f, 1.0f, -1.0f, 0.0f, 4.0f, -3.0f};
        std::vector<int> prompt = {1, 3, -1, 0, 0, 2};
        std::vector<int> gen = {2, 2, 5, -1, 4, -1, -1, -1};
        std::vector<float> pres = {0.5f, 1.0f}, freq = {0.25f, 0.5f}, rep = {2.0f, 1.0f};
        std::vector<float> want = {1.0f, -4.0f, 0.5f, 0.25f, 0.0f, -2.75f,
                                   2.0f, 1.0f, -1.0f, 0.0f, 2.5f, -3.0f};
        int* dl = (int*)cuda_malloc_f(12);
        int* dp = cuda_malloc_i(6); int* dg = cuda_malloc_i(8);
        int* dpr = (int*)cuda_malloc_f(2); int* dfq = (int*)cuda_malloc_f(2);
        int* drp = (int*)cuda_malloc_f(2); int* dout = (int*)cuda_malloc_f(12);
        cuda_memcpy_h2d(dl, logits.data(), 48);
        cuda_memcpy_h2d(dp, prompt.data(), 24);
        cuda_memcpy_h2d(dg, gen.data(), 32);
        cuda_memcpy_h2d(dpr, pres.data(), 8);
        cuda_memcpy_h2d(dfq, freq.data(), 8);
        cuda_memcpy_h2d(drp, rep.data(), 8);
        solve((float*)dl, (int*)dp, (int*)dg, (float*)dpr, (float*)dfq, (float*)drp,
              (float*)dout, 2, 6, 3, 4);
        cuda_sync();
        std::vector<float> got(12);
        cuda_memcpy_d2h(got.data(), dout, 48);
        bool ok = true;
        for (int i = 0; i < 12; i++) if (fabsf(got[i] - want[i]) > 1e-5f) {
            printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false;
        }
        printf("%-16s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }

    // no padding, no seen tokens: identity
    {
        int B = 2, V = 8, P = 2, G = 2;
        std::vector<float> logits((size_t)B * V), pres = {0.0f, 0.0f}, freq = {0.0f, 0.0f}, rep = {1.0f, 1.0f};
        for (auto& x : logits) x = ldist(rng);
        // tokens outside [0,V)? ids must be in range; use high ids so nothing matches... V=8, use 0..7 range tokens but ensure they map to v>=V? impossible.
        // instead: no history at all is impossible (P,G >= 1); use padding only
        std::vector<int> prompt = {-1, -1, -1, -1}, gen = {-1, -1, -1, -1};
        if (!run_case(logits, prompt, gen, pres, freq, rep, B, V, P, G, "all-padding")) return 1;
    }

    // every token seen + heavy repeats
    {
        int B = 4, V = 16, P = 8, G = 8;
        std::vector<float> logits((size_t)B * V), pres(B), freq(B), rep(B);
        for (auto& x : logits) x = ldist(rng);
        for (int b = 0; b < B; b++) { pres[b] = pdist(rng); freq[b] = pdist(rng); rep[b] = rdist(rng); }
        std::vector<int> prompt((size_t)B * P), gen((size_t)B * G);
        for (int b = 0; b < B; b++)
            for (int t = 0; t < P; t++) prompt[(size_t)b * P + t] = (t + b) % V;   // prompt covers all
        for (int b = 0; b < B; b++)
            for (int t = 0; t < G; t++) gen[(size_t)b * G + t] = b % V;            // same token repeated
        if (!run_case(logits, prompt, gen, pres, freq, rep, B, V, P, G, "heavy-repeat")) return 1;
    }

    // padding at both ends + zero penalties
    {
        int B = 3, V = 33, P = 6, G = 5;   // V % 4 != 0 exercises the scalar path
        std::vector<float> logits((size_t)B * V), pres(B, 0.0f), freq(B, 0.0f), rep(B, 2.0f);
        for (auto& x : logits) x = ldist(rng);
        std::vector<int> prompt((size_t)B * P), gen((size_t)B * G);
        for (int b = 0; b < B; b++) {
            for (int t = 0; t < P; t++) prompt[(size_t)b * P + t] = (t % 2 == 0) ? -1 : (b * 7 + t) % V;
            for (int t = 0; t < G; t++) gen[(size_t)b * G + t] = (t == 0 || t == G - 1) ? -1 : (b * 3 + t) % V;
        }
        if (!run_case(logits, prompt, gen, pres, freq, rep, B, V, P, G, "pad-ends-vodd")) return 1;
    }

    // realistic: B=8 V=128256 (V%4==0, exercises the float4 path), P=1024, G=512
    {
        int B = 8, V = 128256, P = 1024, G = 512;
        std::vector<float> logits((size_t)B * V), pres(B), freq(B), rep(B);
        for (auto& x : logits) x = ldist(rng);
        for (int b = 0; b < B; b++) { pres[b] = pdist(rng); freq[b] = pdist(rng); rep[b] = rdist(rng); }
        std::vector<int> prompt((size_t)B * P), gen((size_t)B * G);
        std::uniform_int_distribution<int> tok(0, V - 1);
        for (auto& t : prompt) t = tok(rng);
        for (auto& t : gen) t = tok(rng);
        if (!run_case(logits, prompt, gen, pres, freq, rep, B, V, P, G, "realistic-f4")) return 1;
    }

    printf("fused-logit-penalties: all ok\n");
    return 0;
}
