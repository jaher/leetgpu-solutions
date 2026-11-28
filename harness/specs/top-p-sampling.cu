// Spec: Top-p Sampling (medium)
// LeetGPU challenge 60: exact nucleus-sampling pipeline (softmax, stable
// desc sort, cumsum cutoff, PCG-hashed uniforms, exponential race).
// The GPU kernel must reproduce the reference's chosen token exactly
// (integer output; tol 1e-5 is effectively exact match on the id).
// Perf: V=50000, randn*3 logits, p=0.9, seed=999.
// Signature: solve(const float* logits, const float* p, const int* seed,
//                  int* sampled_token, int vocab_size)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>
#include <algorithm>

extern "C" void solve(const float* logits, const float* p, const int* seed,
                      int* sampled_token, int vocab_size);

// CPU reference pipeline (mirrors challenge.py exactly)
static uint32_t pcg_hash_ref(uint32_t x) {
    uint32_t state = (x * 747796405u + 2891336453u) & 0xFFFFFFFFu;
    uint32_t word = (((state >> ((state >> 28) + 4u)) ^ state) * 277803737u) & 0xFFFFFFFFu;
    return (word >> 22) ^ word;
}

static int ref_top_p(const std::vector<float>& logits, float p_value, int seed_value) {
    int V = (int)logits.size();
    float mx = logits[0];
    for (float v : logits) mx = fmaxf(mx, v);
    std::vector<double> probs(V);
    double sum = 0.0;
    for (int i = 0; i < V; i++) {
        probs[i] = exp((double)logits[i] - mx);
        sum += probs[i];
    }
    for (auto& v : probs) v /= sum;

    // stable descending sort: pairs (prob, idx), ties by increasing idx
    std::vector<int> order(V);
    for (int i = 0; i < V; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return probs[a] > probs[b]; });

    std::vector<double> cum(V);
    double acc = 0.0;
    for (int i = 0; i < V; i++) {
        acc += probs[order[i]];
        cum[i] = acc;
    }
    // searchsorted left: first pos with cum[pos] >= p
    int lo = 0, hi = V;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (cum[mid] < (double)p_value) lo = mid + 1;
        else hi = mid;
    }
    int cutoff = std::min(lo + 1, V);
    cutoff = std::max(cutoff, 1);

    double nucsum = cum[cutoff - 1];
    uint32_t seed_hash = pcg_hash_ref((uint32_t)(seed_value & 0xFFFFFFFFu));
    double best_val = -1e300;
    int best_rank = 0;
    for (int i = 0; i < cutoff; i++) {
        int orig = order[i];
        uint32_t bits = pcg_hash_ref((seed_hash + (uint32_t)orig) & 0xFFFFFFFFu);
        double u = ((double)bits + 0.5) / 4294967296.0;
        double denom = -log(u);
        double val = (probs[orig] / nucsum) / denom;
        if (val > best_val) {
            best_val = val;
            best_rank = i;
        }
    }
    return order[best_rank];
}

static bool run_case(const std::vector<float>& logits, float p, int seed) {
    int V = (int)logits.size();
    float* d_logits = cuda_malloc_f(V);
    float* d_p = cuda_malloc_f(1);
    int* d_seed = (int*)cuda_malloc_i(1);
    int* d_out = (int*)cuda_malloc_i(1);
    upload_f(d_logits, logits);
    upload_f(d_p, std::vector<float>{p});
    upload_i(d_seed, std::vector<int>{seed});
    int zero = 0;
    cuda_memcpy_h2d(d_out, &zero, 4);

    solve(d_logits, d_p, d_seed, d_out, V);
    cuda_sync();

    int got, want = ref_top_p(logits, p, seed);
    cuda_memcpy_d2h(&got, d_out, 4);
    bool ok = (got == want);
    if (!ok) fprintf(stderr, "top-p V=%d p=%g seed=%d: got token %d, want %d\n", V, p, seed, got,
                     want);
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case({1.0f, 2.0f, 3.0f}, 0.95f, 123)) return 1;
    {
        std::mt19937 rng(456);
        std::normal_distribution<float> d(0.0f, 1.0f);
        std::vector<float> v(10);
        for (auto& x : v) x = d(rng);
        if (!run_case(v, 0.9f, 456)) return 1;
        for (auto& x : v) x = d(rng) * 5.0f;
        if (!run_case(v, 0.85f, 789)) return 1;
    }
    if (!run_case(std::vector<float>(50, 0.0f), 0.5f, 111)) return 1;  // all ties!
    {
        std::mt19937 rng(222);
        std::normal_distribution<float> d(0.0f, 3.0f);
        std::vector<float> v(500);
        for (auto& x : v) x = d(rng);
        if (!run_case(v, 0.92f, 222)) return 1;
    }
    {
        std::vector<float> v(200);
        for (int i = 0; i < 200; i++) v[i] = -5.0f + 10.0f * i / 199.0f;
        if (!run_case(v, 0.8f, 333)) return 1;
    }
    {
        std::mt19937 rng(444);
        std::normal_distribution<float> d(0.0f, 2.0f);
        std::vector<float> v(1000);
        for (auto& x : v) x = d(rng);
        if (!run_case(v, 0.95f, 444)) return 1;
        for (auto& x : v) x = d(rng);
        if (!run_case(v, 0.9f, 555)) return 1;
    }
    // perf shape
    {
        std::mt19937 rng(999);
        std::normal_distribution<float> d(0.0f, 3.0f);
        std::vector<float> v(50000);
        for (auto& x : v) x = d(rng);
        if (!run_case(v, 0.9f, 999)) return 1;
    }
    return 0;
}
