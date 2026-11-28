// Spec: Batched Matrix Multiplication (medium)
// LeetGPU challenge 30: C[b] = A[b](M,K) * B[b](K,N), fp32, row-major.
// Perf: BATCH=32, M=N=K=256. tol 1e-5.
// Signature: solve(const float* A, const float* B, float* C, int BATCH, int M,
//                  int N, int K)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* A, const float* B, float* C, int BATCH, int M, int N, int K);

static bool run_case(int batch, int M, int N, int K, unsigned seed) {
    size_t na = (size_t)batch * M * K, nb = (size_t)batch * K * N, nc = (size_t)batch * M * N;
    float *A = cuda_malloc_f(na), *B = cuda_malloc_f(nb), *C = cuda_malloc_f(nc);
    fill_random_f(A, na, -10.0f, 10.0f, seed);
    fill_random_f(B, nb, -10.0f, 10.0f, seed + 1);

    solve(A, B, C, batch, M, N, K);
    cuda_sync();

    std::vector<float> ha, hb, href(nc, 0.0f);
    download_f(A, na, ha);
    download_f(B, nb, hb);
    for (int b = 0; b < batch; b++) {
        const float* ha_b = ha.data() + (size_t)b * M * K;
        const float* hb_b = hb.data() + (size_t)b * K * N;
        float* hr_b = href.data() + (size_t)b * M * N;
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++) {
                double acc = 0.0;
                for (int k = 0; k < K; k++)
                    acc += (double)ha_b[(size_t)i * K + k] * (double)hb_b[(size_t)k * N + j];
                hr_b[(size_t)i * N + j] = (float)acc;
            }
    }

    std::string detail;
    bool ok = compare_f(C, href.data(), nc, 1e-3f, 1e-3f, detail);
    if (!ok) fprintf(stderr, "batched-matmul %dx%dx%dx%d: %s\n", batch, M, N, K, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(1, 4, 4, 4, 1)) return 1;
    if (!run_case(2, 8, 6, 10, 2)) return 1;
    if (!run_case(3, 1, 1, 1, 3)) return 1;
    if (!run_case(4, 16, 17, 15, 4)) return 1;   // non-multiple of tile
    if (!run_case(8, 64, 64, 64, 5)) return 1;
    if (!run_case(32, 256, 256, 256, 6)) return 1;  // perf shape
    return 0;
}
