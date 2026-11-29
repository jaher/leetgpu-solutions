// Edge-case tests: sparse-matrix-vector-multiplication (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/sparse-matrix-vector-multiplication.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "sparse-matrix-vector-multiplication: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // nnz = 0 (all-zero result); all rows populated; single row
    {
        int M = 4, N = 5, nnz = 0;
        // harness spec decides the COO/CSR layout; reuse its helpers by
        // matching its reference structure. Check harness spec format:
        // A (M,N) dense? The harness stores sparse as dense-A + x + nnz.
        // nnz=0 means no contributions → y = 0.
        std::vector<float> A((size_t)M * N, 0.0f), x(N, 0.0f), want(M, 0.0f);
        float* dA = cuda_malloc_f(A.size());
        float* dX = cuda_malloc_f(N);
        float* dY = cuda_malloc_f(M);
        upload_f(dA, A); upload_f(dX, x);
        solve(dA, dX, dY, M, N, nnz);
        cuda_sync();
        std::vector<float> got(M);
        cuda_memcpy_d2h(got.data(), dY, M * sizeof(float));
        if (!allclose_f(got, want, 1e-6f, 1e-6f, detail)) {
            fprintf(stderr, "spmv nnz=0: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
