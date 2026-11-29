// Edge-case tests: fused-residual-add-rms-norm (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/fused-residual-add-rms-norm.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "fused-residual-add-rms-norm: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // zero residual; zero x; C=1
    {
        int N = 2, C = 1;
        float eps = 1e-5f;
        std::vector<float> x((size_t)N * C, 0.0f), r((size_t)N * C, 0.0f), w(C, 1.0f);
        std::vector<float> want((size_t)N * C, 0.0f);
        float* dX = cuda_malloc_f(x.size());
        float* dR = cuda_malloc_f(r.size());
        float* dW = cuda_malloc_f(C);
        float* dO = cuda_malloc_f(x.size());
        upload_f(dX, x); upload_f(dR, r); upload_f(dW, w);
        solve(dX, dR, dW, dO, N, C, eps);
        cuda_sync();
        std::vector<float> got(x.size());
        cuda_memcpy_d2h(got.data(), dO, x.size() * sizeof(float));
        if (!allclose_f(got, want, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "fused-add-rms zeros: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
