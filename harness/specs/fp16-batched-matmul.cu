// Spec: FP16 Batched Matrix Multiplication (medium)
// LeetGPU challenge 57: C[b] = A[b](M,K) * B[b](K,N), fp16 in/out, fp32 acc.
// tol 0.05. Perf: BATCH=32, M=N=K=256.
// Signature: solve(const half* A, const half* B, half* C, int BATCH, int M,
//                  int N, int K)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const unsigned short* A, const unsigned short* B, unsigned short* C,
                      int BATCH, int M, int N, int K);

static bool run_case(int batch, int M, int N, int K, unsigned seed) {
    size_t na = (size_t)batch * M * K, nb = (size_t)batch * K * N, nc = (size_t)batch * M * N;
    unsigned short *A = cuda_malloc_h(na), *B = cuda_malloc_h(nb), *C = cuda_malloc_h(nc);
    fill_random_h(A, na, -5.0f, 5.0f, seed);
    fill_random_h(B, nb, -5.0f, 5.0f, seed + 1);

    solve(A, B, C, batch, M, N, K);
    cuda_sync();

    std::vector<float> ha, hb, href(nc, 0.0f);
    download_h(A, na, ha);
    download_h(B, nb, hb);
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
    bool ok = compare_h(C, href.data(), nc, 0.05f, 0.05f, detail);
    if (!ok) fprintf(stderr, "fp16-batched-matmul %dx%dx%dx%d: %s\n", batch, M, N, K, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(2, 2, 2, 3, 1)) return 1;
    if (!run_case(1, 3, 3, 3, 2)) return 1;
    if (!run_case(4, 2, 2, 2, 3)) return 1;
    if (!run_case(8, 4, 3, 2, 4)) return 1;
    if (!run_case(16, 16, 16, 16, 5)) return 1;
    if (!run_case(2, 8, 6, 4, 6)) return 1;
    if (!run_case(32, 256, 256, 256, 7)) return 1;  // perf shape
    return 0;
}
