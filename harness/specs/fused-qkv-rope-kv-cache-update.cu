// Spec: Fused QKV + RoPE + KV-cache update (medium)
// LeetGPU challenge 115: qkv = x @ W_qkv; split q/k/v; RoPE (half-split,
// cos/sin from cos_sin_cache[pos]) on q -> Q_out and k ->
// K_cache[b,h,pos]; v -> V_cache[b,h,pos]. tol 1e-4.
// Perf: B=64, d_model=4096, H_q=32, H_kv=8, D=128, S_max=2048.
// Signature: solve(const float* x, const float* W_qkv,
//                  const float* cos_sin_cache, const int* positions,
//                  float* K_cache, float* V_cache, float* Q_out, int B,
//                  int d_model, int H_q, int H_kv, int D, int S_max)
#include "../spec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* x, const float* W_qkv, const float* cos_sin_cache,
                      const int* positions, float* K_cache, float* V_cache, float* Q_out, int B,
                      int d_model, int H_q, int H_kv, int D, int S_max);

namespace {

struct Case {
    int B, d_model, H_q, H_kv, D, S_max;
    unsigned seed;
    bool zero_x;
};

void reference(const std::vector<float>& x, const std::vector<float>& W,
               const std::vector<float>& cs, const std::vector<int>& pos, std::vector<float>& qo,
               std::vector<float>& kc, std::vector<float>& vc, int B, int dm, int Hq, int Hkv,
               int D, int Smax) {
    int N = (Hq + 2 * Hkv) * D;
    qo.assign((size_t)B * Hq * D, 0.0f);
    // caches come in pre-zeroed (platform); reference writes only at pos
    kc.assign((size_t)B * Hkv * Smax * D, 0.0f);
    vc.assign((size_t)B * Hkv * Smax * D, 0.0f);
    int half = D / 2;
    for (int b = 0; b < B; b++) {
        // qkv row
        std::vector<float> qkv(N);
        for (int n = 0; n < N; n++) {
            float acc = 0.0f;
            for (int k = 0; k < dm; k++) acc += x[(size_t)b * dm + k] * W[(size_t)k * N + n];
            qkv[n] = acc;
        }
        int p = pos[b];
        float cosv = cs[(size_t)p * D];
        // note: cos_sin_cache row is [cos(0..half), sin(0..half)] but built
        // as cos repeated per pair? upstream builds [cos*s, sin*s] with
        // s = arange(D/2) exponents repeated — we mirror the generator:
        // cache[pos, j] = cos(w_j) for j < half, sin(w_j) for j >= half.
        auto rope = [&](const float* t, float* out) {
            for (int j = 0; j < half; j++) {
                float c = cs[(size_t)p * D + j];
                float s = cs[(size_t)p * D + half + j];
                float t1 = t[j], t2 = t[half + j];
                out[j] = t1 * c - t2 * s;
                out[half + j] = t2 * c + t1 * s;
            }
        };
        for (int h = 0; h < Hq; h++) rope(&qkv[(size_t)h * D], &qo[((size_t)b * Hq + h) * D]);
        for (int h = 0; h < Hkv; h++) {
            int koff = Hq * D;
            rope(&qkv[koff + (size_t)h * D],
                 &kc[(((size_t)b * Hkv + h) * Smax + p) * D]);
            int voff = (Hq + Hkv) * D;
            for (int d = 0; d < D; d++)
                vc[(((size_t)b * Hkv + h) * Smax + p) * D + d] = qkv[voff + (size_t)h * D + d];
        }
    }
}

bool check_case(const Case& c, std::string& detail) {
    int B = c.B, dm = c.d_model, Hq = c.H_q, Hkv = c.H_kv, D = c.D, Smax = c.S_max;
    int N = (Hq + 2 * Hkv) * D;
    size_t nx = (size_t)B * dm, nw = (size_t)dm * N, ncs = (size_t)Smax * D;
    size_t nq = (size_t)B * Hq * D, nkv = (size_t)B * Hkv * Smax * D;
    std::mt19937 rng(c.seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> x(nx), W(nw), cs(ncs);
    std::vector<int> pos(B);
    std::uniform_int_distribution<int> up(0, Smax - 1);
    for (auto& v : x) v = c.zero_x ? 0.0f : u(rng);
    for (auto& v : W) v = u(rng) * 0.05f;
    // cos_sin_cache built like upstream: theta^(2j/D) frequencies
    for (int s = 0; s < Smax; s++) {
        for (int j = 0; j < D / 2; j++) {
            float freq = std::pow(10000.0f, -2.0f * j / D);
            float ang = s * freq;
            cs[(size_t)s * D + j] = std::cos(ang);
            cs[(size_t)s * D + D / 2 + j] = std::sin(ang);
        }
    }
    for (auto& v : pos) v = up(rng);

    float *dX = cuda_malloc_f(nx), *dW = cuda_malloc_f(nw), *dCS = cuda_malloc_f(ncs);
    float *dKC = cuda_malloc_f(nkv), *dVC = cuda_malloc_f(nkv), *dQO = cuda_malloc_f(nq);
    int* dP = (int*)cuda_malloc_i(B);
    upload_f(dX, x);
    upload_f(dW, W);
    upload_f(dCS, cs);
    upload_i(dP, pos);

    solve(dX, dW, dCS, dP, dKC, dVC, dQO, B, dm, Hq, Hkv, D, Smax);
    cuda_sync();

    std::vector<float> qo, kc, vc;
    reference(x, W, cs, pos, qo, kc, vc, B, dm, Hq, Hkv, D, Smax);
    bool ok = compare_f(dQO, qo.data(), nq, 1e-4f, 1e-4f, detail);
    if (ok) ok = compare_f(dKC, kc.data(), nkv, 1e-4f, 1e-4f, detail);
    if (ok) ok = compare_f(dVC, vc.data(), nkv, 1e-4f, 1e-4f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    const Case cases[] = {
        {1, 4, 1, 1, 2, 1, 0, false},
        {2, 4, 2, 1, 4, 2, 1, false},
        {3, 6, 3, 3, 2, 4, 2, false},
        {4, 8, 4, 2, 8, 8, 3, true},   // zero x
        {16, 64, 8, 2, 16, 32, 4, false},
        {32, 128, 8, 8, 32, 64, 5, false},
        {30, 100, 5, 5, 6, 30, 6, false},
        {100, 96, 6, 3, 10, 255, 7, false},
        {64, 512, 8, 2, 64, 512, 8, false},
        {128, 1024, 16, 4, 64, 1024, 9, false},
        {64, 4096, 32, 8, 128, 2048, 42, false}, // perf shape
    };
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            fprintf(stderr, "qkv-rope B=%d dm=%d Hq=%d Hkv=%d D=%d: %s\n", c.B, c.d_model,
                    c.H_q, c.H_kv, c.D, detail.c_str());
            return 1;
        }
    }
    return 0;
}
