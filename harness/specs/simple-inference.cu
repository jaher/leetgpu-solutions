// Spec: Simple Inference (easy) — CUDA-equivalent of LeetGPU challenge 41.
// Linear layer: output[b,o] = sum_k input[b,k] * weight[o,k] + bias[o]
// (bias optional). Weight is (out_features, in_features) like nn.Linear.
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* input, const float* weight, const float* bias,
                      float* output, int batch, int in_features, int out_features);

static bool run_case(int batch, int in_f, int out_f, bool use_bias, unsigned seed) {
    size_t ni = (size_t)batch * in_f, nw = (size_t)out_f * in_f, no = (size_t)batch * out_f;
    float* in = cuda_malloc_f(ni);
    float* w = cuda_malloc_f(nw);
    float* b = use_bias ? cuda_malloc_f(out_f) : nullptr;
    float* out = cuda_malloc_f(no);
    fill_random_f(in, ni, -10.0f, 10.0f, seed);
    fill_random_f(w, nw, -1.0f, 1.0f, seed + 1);
    if (use_bias) fill_random_f(b, out_f, -0.5f, 0.5f, seed + 2);

    solve(in, w, b, out, batch, in_f, out_f);
    cuda_sync();

    std::vector<float> hi, hw, hb, href(no, 0.0f);
    download_f(in, ni, hi);
    download_f(w, nw, hw);
    if (use_bias) download_f(b, out_f, hb);
    for (int r = 0; r < batch; r++) {
        for (int o = 0; o < out_f; o++) {
            double acc = use_bias ? hb[o] : 0.0;
            for (int k = 0; k < in_f; k++)
                acc += (double)hi[(size_t)r * in_f + k] * (double)hw[(size_t)o * in_f + k];
            href[(size_t)r * out_f + o] = (float)acc;
        }
    }

    std::string detail;
    bool ok = compare_f(out, href.data(), no, 1e-3f, 1e-3f, detail);
    if (!ok) fprintf(stderr, "simple-inference %dx%dx%d bias=%d: %s\n", batch, in_f, out_f,
                     (int)use_bias, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(1, 2, 2, true, 1)) return 1;          // basic 2->2
    if (!run_case(3, 1, 1, true, 2)) return 1;          // single in/out
    if (!run_case(2, 3, 2, false, 3)) return 1;         // no bias
    if (!run_case(8, 4, 3, true, 4)) return 1;          // batch
    if (!run_case(16, 10, 5, true, 5)) return 1;        // larger
    if (!run_case(1, 20, 1, true, 6)) return 1;         // many features
    if (!run_case(1000, 512, 256, true, 7)) return 1;   // perf shape
    return 0;
}
