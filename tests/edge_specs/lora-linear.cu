// Edge-case tests: lora-linear (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/lora-linear.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "lora-linear: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // rank=1; lora_scale=0 (pure W); prime dims
    {
        std::mt19937 rng(181);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        auto run = [&](int batch, int din, int dout, int rank, float scale) {
            size_t nx = (size_t)batch * din, nw = (size_t)dout * din;
            size_t na = (size_t)rank * din, nb = (size_t)dout * rank, no = (size_t)batch * dout;
            std::vector<float> x(nx), W(nw), A(na), B(nb), want(no, 0.f);
            for (auto& v : x) v = u(rng);
            for (auto& v : W) v = u(rng) * 0.1f;
            for (auto& v : A) v = u(rng) * 0.1f;
            for (auto& v : B) v = u(rng) * 0.1f;
            for (int b = 0; b < batch; b++)
                for (int o = 0; o < dout; o++) {
                    float acc = 0.0f;
                    for (int i = 0; i < din; i++)
                        acc += x[(size_t)b * din + i] * W[(size_t)o * din + i];
                    // LoRA: (x @ A^T) @ B^T * scale: h = x(din) → A(rank,din)
                    // A x: rank = A[r, :din]·x; out += B[o, r] * (that) * scale
                    std::vector<float> ax(rank, 0.f);
                    for (int r = 0; r < rank; r++)
                        for (int i = 0; i < din; i++)
                            ax[r] += x[(size_t)b * din + i] * A[(size_t)r * din + i];
                    for (int r = 0; r < rank; r++) acc += scale * B[(size_t)o * rank + r] * ax[r];
                    want[(size_t)b * dout + o] = acc;
                }
            float* dX = cuda_malloc_f(nx);
            float* dW = cuda_malloc_f(nw);
            float* dA = cuda_malloc_f(na);
            float* dB = cuda_malloc_f(nb);
            float* dO = cuda_malloc_f(no);
            upload_f(dX, x); upload_f(dW, W); upload_f(dA, A); upload_f(dB, B);
            solve(dX, dW, dA, dB, dO, batch, din, dout, rank, scale);
            cuda_sync();
            std::vector<float> got(no);
            cuda_memcpy_d2h(got.data(), dO, no * sizeof(float));
            bool ok = allclose_f(got, want, 1e-3f, 1e-3f, detail);
            cuda_free_all();
            return ok;
        };
        if (!run(2, 4, 4, 1, 1.0f)) { fprintf(stderr, "lora rank=1: %s\n", detail.c_str()); fails++; }
        if (!run(1, 8, 6, 2, 0.0f)) { fprintf(stderr, "lora scale=0: %s\n", detail.c_str()); fails++; }
        if (!run(2, 13, 7, 3, 0.5f)) { fprintf(stderr, "lora prime: %s\n", detail.c_str()); fails++; }
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
