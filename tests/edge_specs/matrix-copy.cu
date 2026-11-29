// Edge-case tests: matrix-copy (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/matrix-copy.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "matrix-copy: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // 1-element and prime sizes; copy must be bit-exact (flat N, A -> B)
    {
        std::mt19937 rng(41);
        std::uniform_real_distribution<float> u(-1e30f, 1e30f);
        for (int n : {1, 101, 707}) {
            std::vector<float> in((size_t)n);
            for (auto& v : in) v = u(rng);
            float* dA = cuda_malloc_f(in.size());
            float* dB = cuda_malloc_f(in.size());
            upload_f(dA, in);
            solve(dA, dB, n);
            cuda_sync();
            std::vector<float> got(in.size());
            cuda_memcpy_d2h(got.data(), dB, in.size() * sizeof(float));
            if (!bits_equal_f(got.data(), in.data(), in.size())) {
                char buf[64];
                snprintf(buf, sizeof(buf), "matcopy n=%d: bit mismatch", n);
                detail = buf;
                fprintf(stderr, "%s\n", buf);
                fails++;
            }
            cuda_free_all();
        }
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
