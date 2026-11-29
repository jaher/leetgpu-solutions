// Edge-case tests: matrix-transpose (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/matrix-transpose.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "matrix-transpose: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // 1x1, 1xN, Nx1, prime dims
    auto checkT = [&](int rows, int cols, std::mt19937& rng) -> bool {
        std::uniform_real_distribution<float> u(-100.f, 100.f);
        std::vector<float> in((size_t)rows * cols), want((size_t)rows * cols);
        for (auto& v : in) v = u(rng);
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++) want[(size_t)c * rows + r] = in[(size_t)r * cols + c];
        float* dI = cuda_malloc_f(in.size());
        float* dO = cuda_malloc_f(in.size());
        upload_f(dI, in);
        solve(dI, dO, rows, cols);
        cuda_sync();
        std::vector<float> got(in.size());
        cuda_memcpy_d2h(got.data(), dO, in.size() * sizeof(float));
        bool ok = allclose_f(got, want, 0.0f, 0.0f, detail);
        cuda_free_all();
        return ok;
    };
    {
        std::mt19937 rng(21);
        if (!checkT(1, 1, rng)) { fprintf(stderr, "transpose 1x1: %s\n", detail.c_str()); fails++; }
        if (!checkT(1, 17, rng)) { fprintf(stderr, "transpose 1x17: %s\n", detail.c_str()); fails++; }
        if (!checkT(17, 1, rng)) { fprintf(stderr, "transpose 17x1: %s\n", detail.c_str()); fails++; }
        if (!checkT(101, 7, rng)) { fprintf(stderr, "transpose 101x7: %s\n", detail.c_str()); fails++; }
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
