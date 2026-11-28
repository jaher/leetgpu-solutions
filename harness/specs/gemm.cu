// Spec: GEMM (medium)
// LeetGPU challenge 22: C = alpha*A*B + beta*C on fp16 tensors, accumulate fp32.
// A(M,K), B(K,N), C(M,N) fp16; tol 0.05 (fp16 output rounding).
// Perf: M=N=K=1024.
// Signature: solve(const half* A, const half* B, half* C, int M, int N, int K,
//                  float alpha, float beta)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const unsigned short* A, const unsigned short* B, unsigned short* C, int M,
                      int N, int K, float alpha, float beta);

static bool run_case(int M, int N, int K, float alpha, float beta, unsigned seed) {
    size_t na = (size_t)M * K, nb = (size_t)K * N, nc = (size_t)M * N;
    unsigned short *A = cuda_malloc_h(na), *B = cuda_malloc_h(nb), *C = cuda_malloc_h(nc);
    fill_random_h(A, na, -1.0f, 1.0f, seed);
    fill_random_h(B, nb, -1.0f, 1.0f, seed + 1);
    fill_random_h(C, nc, -1.0f, 1.0f, seed + 2);

    std::vector<float> ha, hb, hc0;
    download_h(A, na, ha);
    download_h(B, nb, hb);
    download_h(C, nc, hc0);

    solve(A, B, C, M, N, K, alpha, beta);
    cuda_sync();

    // reference in fp32/fp64
    std::vector<float> href(nc);
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++)
                acc += (double)ha[(size_t)i * K + k] * (double)hb[(size_t)k * N + j];
            href[(size_t)i * N + j] = (float)(alpha * acc + beta * hc0[(size_t)i * N + j]);
        }

    std::string detail;
    bool ok = compare_h(C, href.data(), nc, 0.05f, 0.05f, detail);
    if (!ok) fprintf(stderr, "gemm %dx%dx%d a=%g b=%g: %s\n", M, N, K, alpha, beta, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(16, 16, 16, 1.0f, 0.0f, 1)) return 1;
    if (!run_case(16, 16, 16, 1.0f, 1.0f, 2)) return 1;
    if (!run_case(32, 32, 32, 0.5f, 0.5f, 3)) return 1;
    if (!run_case(16, 32, 16, 1.0f, 1.0f, 4)) return 1;
    if (!run_case(1, 1, 1, 2.0f, -1.0f, 5)) return 1;
    if (!run_case(64, 64, 64, 1.0f, 0.5f, 6)) return 1;
    if (!run_case(1024, 1024, 1024, 1.0f, 1.0f, 7)) return 1;  // perf shape
    return 0;
}
