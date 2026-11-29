// Edge-case tests: 1d-convolution (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/1d-convolution.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "1d-convolution: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // kernel == input size (single output); kernel of 1 (identity);
    // cross-correlation with VALID output size (i - k + 1)
    {
        auto ref = [&](const std::vector<float>& in, const std::vector<float>& k) {
            int osize = (int)in.size() - (int)k.size() + 1;
            std::vector<float> want(osize, 0.0f);
            for (int i = 0; i < osize; i++)
                for (int j = 0; j < (int)k.size(); j++) want[i] += in[i + j] * k[j];
            return want;
        };
        std::vector<std::pair<std::vector<float>, std::vector<float>>> cases = {
            {{1, 2, 3}, {1}},                 // identity
            {{1, 2, 3}, {1, 2, 3}},           // k == isize → 1 output
            {{1, 2, 3, 4, 5, 6, 7}, {2, -1}}, // prime-ish mix
        };
        for (auto& cse : cases) {
            auto& in = cse.first;
            auto& k = cse.second;
            int isize = (int)in.size(), ksize = (int)k.size();
            auto want = ref(in, k);
            int osize = (int)want.size();
            float* dI = cuda_malloc_f(isize);
            float* dK = cuda_malloc_f(ksize);
            float* dO = cuda_malloc_f(osize);
            upload_f(dI, in); upload_f(dK, k);
            solve(dI, dK, dO, isize, ksize);
            cuda_sync();
            std::vector<float> got(osize);
            cuda_memcpy_d2h(got.data(), dO, osize * sizeof(float));
            if (!allclose_f(got, want, 1e-5f, 1e-5f, detail)) {
                fprintf(stderr, "conv1d isize=%d ksize=%d: %s\n", isize, ksize, detail.c_str());
                fails++;
            }
            cuda_free_all();
        }
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
