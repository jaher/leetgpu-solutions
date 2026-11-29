// Spec: ViT Patch Embedding (medium)
// LeetGPU challenge 118: extract P×P patches -> (B,N,C*P*P); tokens =
// patches @ W^T + bias (W (D,C*P*P)); prepend CLS; add pos_embed (N+1,D).
// tol 1e-4. Perf: B=64, C=3, H=W=224, P=16, D=768 (ViT-B/16).
// Signature: solve(const float* images, const float* patch_weight,
//                  const float* patch_bias, const float* cls_token,
//                  const float* pos_embed, float* output, int B, int C,
//                  int H, int W, int P, int D)
#include "../spec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* images, const float* patch_weight, const float* patch_bias,
                      const float* cls_token, const float* pos_embed, float* output, int B, int C,
                      int H, int W, int P, int D);

namespace {

struct Case {
    int B, C, H, W, P, D;
    unsigned seed;
    float fill;  // NaN = random
};

void reference(const std::vector<float>& im, const std::vector<float>& Wt,
               const std::vector<float>& bias, const std::vector<float>& cls,
               const std::vector<float>& pos, std::vector<float>& out, int B, int C, int H, int Wi,
               int P, int D) {
    int gh = H / P, gw = Wi / P;
    long long N = (long long)gh * gw;
    long long K = (long long)C * P * P;
    out.assign((size_t)B * (N + 1) * D, 0.0f);
    for (int b = 0; b < B; b++) {
        for (int n = 0; n < N; n++) {
            int phh = n / gw, pww = n % gw;
            // tokens[n] = patches[n] · W^T + bias
            for (int d = 0; d < D; d++) {
                float acc = bias[d];
                for (int c = 0; c < C; c++)
                    for (int ph = 0; ph < P; ph++)
                        for (int pw = 0; pw < P; pw++) {
                            float v = im[(((size_t)b * C + c) * H + (size_t)phh * P + ph) * Wi +
                                         (size_t)pww * P + pw];
                            long long k = ((long long)c * P + ph) * P + pw;
                            acc += v * Wt[(size_t)d * K + k];
                        }
                out[((size_t)b * (N + 1) + (n + 1)) * D + d] = acc + pos[(size_t)(n + 1) * D + d];
            }
        }
        for (int d = 0; d < D; d++)
            out[(size_t)b * (N + 1) * D + d] = cls[d] + pos[d];
    }
}

bool check_case(const Case& c, std::string& detail) {
    int B = c.B, C = c.C, H = c.H, W = c.W, P = c.P, D = c.D;
    int gh = H / P, gw = W / P;
    long long N = (long long)gh * gw, K = (long long)C * P * P;
    size_t nim = (size_t)B * C * H * W, nw = (size_t)D * K, npos = (size_t)(N + 1) * D;
    std::mt19937 rng(c.seed);
    std::vector<float> im(nim), Wt(nw), bias(D), cls(D), pos(npos);
    if (std::isnan(c.fill)) {
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (auto& v : im) v = u(rng);
        for (auto& v : Wt) v = u(rng) * 0.1f;
        for (auto& v : bias) v = u(rng) * 0.1f;
        for (auto& v : cls) v = u(rng) * 0.1f;
        for (auto& v : pos) v = u(rng) * 0.1f;
    } else {
        std::uniform_real_distribution<float> uw(-1.0f, 1.0f);
        std::fill(im.begin(), im.end(), c.fill);
        for (auto& v : Wt) v = uw(rng) * 0.1f;
        for (auto& v : bias) v = uw(rng) * 0.1f;
        for (auto& v : cls) v = uw(rng) * 0.1f;
        for (auto& v : pos) v = uw(rng) * 0.1f;
    }
    size_t no = (size_t)B * (N + 1) * D;
    float *dI = cuda_malloc_f(nim), *dW = cuda_malloc_f(nw), *dB = cuda_malloc_f(D);
    float *dC = cuda_malloc_f(D), *dP = cuda_malloc_f(npos), *dO = cuda_malloc_f(no);
    upload_f(dI, im);
    upload_f(dW, Wt);
    upload_f(dB, bias);
    upload_f(dC, cls);
    upload_f(dP, pos);
    solve(dI, dW, dB, dC, dP, dO, B, C, H, W, P, D);
    cuda_sync();
    std::vector<float> href, got(no);
    reference(im, Wt, bias, cls, pos, href, B, C, H, W, P, D);
    cuda_memcpy_d2h(got.data(), dO, no * sizeof(float));
    bool ok = compare_f(dO, href.data(), no, 1e-4f, 1e-4f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    const Case cases[] = {
        {1, 1, 2, 2, 2, 4, 1, std::nanf("")},
        {2, 3, 4, 4, 2, 8, 2, std::nanf("")},
        {1, 3, 8, 8, 4, 16, 3, 0.0f},
        {2, 3, 16, 16, 4, 32, 4, -1.5f},
        {4, 3, 32, 32, 16, 64, 5, std::nanf("")},
        {2, 3, 64, 64, 8, 128, 6, std::nanf("")},
        {3, 3, 30, 30, 5, 100, 7, std::nanf("")},  // non-pow2, P=5
        {5, 1, 18, 24, 6, 48, 8, std::nanf("")},   // non-square
        {8, 3, 224, 224, 16, 192, 9, std::nanf("")},
        {2, 3, 96, 96, 8, 256, 10, std::nanf("")},
        {64, 3, 224, 224, 16, 768, 0, std::nanf("")}, // perf shape
    };
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            fprintf(stderr, "vit-patch B=%d C=%d H=%d W=%d P=%d D=%d: %s\n", c.B, c.C, c.H, c.W,
                    c.P, c.D, detail.c_str());
            return 1;
        }
    }
    return 0;
}
