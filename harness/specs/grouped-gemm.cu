// Spec: Grouped GEMM (medium)
// LeetGPU challenge 99: C[offsets[g]:offsets[g+1]] =
// A[offsets[g]:offsets[g+1]] @ B[g]; groups may be empty. tol 1e-4.
// Perf: G=8, M_total=8192, K=1024, N=2048 (unbalanced routing).
// Signature: solve(const float* A, const float* B, const int* group_offsets,
//                  float* C, int G, int M_total, int K, int N)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* A, const float* B, const int* group_offsets, float* C, int G,
                      int M_total, int K, int N);

namespace {

struct Case {
    std::vector<int> sizes;
    int K, N;
    unsigned seed;
    int kind;  // 0 = uniform, 1 = zero_a, 2 = all_negative
};

bool check_case(const Case& c, std::string& detail) {
    int G = (int)c.sizes.size();
    int M_total = 0;
    for (int s : c.sizes) M_total += s;
    int K = c.K, N = c.N;
    size_t na = (size_t)M_total * K, nb = (size_t)G * K * N, nc = (size_t)M_total * N;
    std::mt19937 rng(c.seed);
    std::uniform_real_distribution<float> u01(-1.0f, 1.0f);
    std::uniform_real_distribution<float> upos(0.1f, 1.0f);
    std::vector<float> A(na), B(nb);
    if (c.kind == 1)
        std::fill(A.begin(), A.end(), 0.0f);
    else if (c.kind == 2)
        for (auto& v : A) v = -upos(rng);
    else
        for (auto& v : A) v = u01(rng);
    for (auto& v : B) v = u01(rng);
    std::vector<int> off(G + 1, 0);
    for (int g = 0; g < G; g++) off[g + 1] = off[g] + c.sizes[g];

    float* dA = cuda_malloc_f(na);
    float* dB = cuda_malloc_f(nb);
    float* dC = cuda_malloc_f(nc);
    int* dO = (int*)cuda_malloc_i(off.size());
    upload_f(dA, A);
    upload_f(dB, B);
    upload_i(dO, off);

    solve(dA, dB, dO, dC, G, M_total, K, N);
    cuda_sync();

    // CPU reference
    std::vector<float> href(nc, 0.0f);
    for (int g = 0; g < G; g++) {
        int start = off[g], end = off[g + 1];
        for (int m = start; m < end; m++)
            for (int n = 0; n < N; n++) {
                float acc = 0.0f;
                for (int k = 0; k < K; k++)
                    acc += A[(size_t)m * K + k] * B[((size_t)g * K + k) * N + n];
                href[(size_t)m * N + n] = acc;
            }
    }
    std::vector<float> got(nc);
    cuda_memcpy_d2h(got.data(), dC, nc * sizeof(float));
    bool ok = compare_f(dC, href.data(), nc, 1e-4f, 1e-4f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    const Case cases[] = {
        {{1}, 4, 4, 1, 0},                       // single group, single row
        {{8}, 16, 16, 2, 0},                     // degenerate to one matmul
        {{3, 3}, 8, 8, 3, 1},                    // zero A
        {{0, 4, 0, 2, 0}, 8, 8, 5, 0},           // empty groups incl. boundaries
        {{16, 16, 16, 16}, 32, 32, 6, 0},        // 4 even groups
        {{4, 12, 20, 8, 32, 2, 16, 6}, 64, 64, 7, 0}, // 8 uneven groups
        {{7, 11, 13}, 33, 27, 8, 0},             // non-pow2 dims
        {{10, 20, 30}, 16, 16, 9, 2},            // all negative
        {{200, 250, 300, 180, 220, 310, 160, 280}, 128, 512, 11, 0}, // MoE-style
        {{1, 0, 3, 0, 2, 5}, 8, 8, 12, 0},       // mixed empties
    };
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            int mt = 0;
            for (int s : c.sizes) mt += s;
            fprintf(stderr, "grouped-gemm M=%d K=%d N=%d G=%zu: %s\n", mt, c.K, c.N,
                    c.sizes.size(), detail.c_str());
            return 1;
        }
    }
    return 0;
}
