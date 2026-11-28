// Spec: Parallel Merge (medium)
// LeetGPU challenge 71: merge sorted A(M), B(N) into sorted C(M+N). Exact.
// Perf: M=N=25M.
// Signature: solve(const float* A, const float* B, float* C, int M, int N)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* A, const float* B, float* C, int M, int N);

static bool run_case(int M, int N, unsigned seed) {
    // sorted random arrays
    std::vector<float> ha(M), hb(N);
    unsigned s = seed;
    float run_a = 0.0f, run_b = 0.0f;
    for (int i = 0; i < M; i++) {
        s = s * 1664525u + 1013904223u;
        run_a += (float)((s >> 8) & 0xFF) / 256.0f;
        ha[i] = run_a;
    }
    for (int i = 0; i < N; i++) {
        s = s * 1664525u + 1013904223u;
        run_b += (float)((s >> 8) & 0xFF) / 256.0f + 0.5f;
        hb[i] = run_b;
    }

    float* dA = cuda_malloc_f(M ? M : 1);
    float* dB = cuda_malloc_f(N ? N : 1);
    float* dC = cuda_malloc_f((size_t)M + N);
    upload_f(dA, ha);
    upload_f(dB, hb);

    solve(dA, dB, dC, M, N);
    cuda_sync();

    // reference: standard merge
    std::vector<float> href((size_t)M + N);
    size_t ia = 0, ib = 0, oc = 0;
    while (ia < (size_t)M && ib < (size_t)N)
        href[oc++] = (ha[ia] <= hb[ib]) ? ha[ia++] : hb[ib++];
    while (ia < (size_t)M) href[oc++] = ha[ia++];
    while (ib < (size_t)N) href[oc++] = hb[ib++];

    std::string detail;
    bool ok = compare_f(dC, href.data(), (size_t)M + N, 0.0f, 0.0f, detail);
    if (!ok) fprintf(stderr, "parallel-merge M=%d N=%d: %s\n", M, N, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(1, 1, 1)) return 1;
    if (!run_case(2, 3, 2)) return 1;
    if (!run_case(128, 256, 3)) return 1;
    if (!run_case(100000, 7, 4)) return 1;       // skewed
    if (!run_case(25000000, 25000000, 5)) return 1;  // perf shape
    return 0;
}
