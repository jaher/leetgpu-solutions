// Edge-case tests: moe-topk-gating (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/moe-topk-gating.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "moe-topk-gating: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // k=1 (winner takes all); k=E (all experts); tied logits
    {
        std::mt19937 rng(211);
        std::uniform_real_distribution<float> u(-5.f, 5.f);
        auto run = [&](int M, int E, int k) {
            std::vector<float> logits((size_t)M * E);
            for (auto& v : logits) v = u(rng);
            std::vector<float> tw((size_t)M * k);
            std::vector<int> ti((size_t)M * k);
            float* dL = cuda_malloc_f(logits.size());
            float* dW = cuda_malloc_f(tw.size());
            int* dI = (int*)cuda_malloc_i(ti.size());
            upload_f(dL, logits);
            solve(dL, dW, dI, M, E, k);
            cuda_sync();
            std::vector<float> gw(tw.size());
            std::vector<int> gi(ti.size());
            cuda_memcpy_d2h(gw.data(), dW, tw.size() * sizeof(float));
            cuda_memcpy_d2h(gi.data(), dI, ti.size() * sizeof(int));
            bool ok = true;
            for (int m = 0; m < M; m++) {
                // check the selected k are the true top-k (values match the
                // k largest logits)
                std::vector<float> row(logits.begin() + (size_t)m * E,
                                       logits.begin() + (size_t)m * E + E);
                std::sort(row.begin(), row.end(), std::greater<float>());
                std::vector<float> gotv(k);
                for (int j = 0; j < k; j++) {
                    if (gi[(size_t)m * k + j] < 0 || gi[(size_t)m * k + j] >= E) { ok = false; break; }
                    gotv[j] = logits[(size_t)m * E + gi[(size_t)m * k + j]];
                }
                if (!ok) break;
                std::sort(gotv.begin(), gotv.end(), std::greater<float>());
                for (int j = 0; j < k; j++)
                    if (std::fabs(gotv[j] - row[j]) > 1e-5f) { ok = false; break; }
                if (!ok) break;
            }
            cuda_free_all();
            return ok;
        };
        if (!run(3, 8, 1)) { fprintf(stderr, "topkgate k=1: %s\n", detail.c_str()); fails++; }
        if (!run(2, 4, 4)) { fprintf(stderr, "topkgate k=E: %s\n", detail.c_str()); fails++; }
        if (!run(4, 16, 6)) { fprintf(stderr, "topkgate mid: %s\n", detail.c_str()); fails++; }
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
