// Spec: Hadamard Transform (medium)
// LeetGPU challenge 103: fast Walsh-Hadamard per row (B,N), N pow2,
// result / sqrt(N). tol 1e-4.
// Perf: B=8192, N=4096.
// Signature: solve(const float* input, float* output, int B, int N)
#include "../spec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* input, float* output, int B, int N);

namespace {

void reference(const std::vector<float>& in, std::vector<float>& out, int B, int N) {
    out = in;
    for (int b = 0; b < B; b++) {
        float* x = &out[(size_t)b * N];
        for (int h = 1; h < N; h <<= 1) {
            for (int blk = 0; blk < N; blk += 2 * h) {
                for (int j = 0; j < h; j++) {
                    float a = x[blk + j];
                    float b2 = x[blk + j + h];
                    x[blk + j] = a + b2;
                    x[blk + j + h] = a - b2;
                }
            }
        }
        float scale = 1.0f / std::sqrt((float)N);
        for (int j = 0; j < N; j++) x[j] *= scale;
    }
}

bool check_case(int B, int N, unsigned seed, bool handmade, const std::vector<float>& hv,
                std::string& detail) {
    std::vector<float> in((size_t)B * N);
    if (handmade) {
        in = hv;
    } else {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (auto& v : in) v = u(rng);
    }
    float* dI = cuda_malloc_f(in.size());
    float* dO = cuda_malloc_f(in.size());
    upload_f(dI, in);
    solve(dI, dO, B, N);
    cuda_sync();
    std::vector<float> href, got(in.size());
    reference(in, href, B, N);
    cuda_memcpy_d2h(got.data(), dO, in.size() * sizeof(float));
    bool ok = compare_f(dO, href.data(), in.size(), 1e-4f, 1e-4f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    struct HC {
        int B, N;
        std::vector<float> v;
    };
    const HC hcs[] = {
        {3, 1, {1.5f, -2.0f, 0.0f}},
        {1, 2, {1.0f, -1.0f}},
        {2, 4, {1.0f, 2.0f, 3.0f, 4.0f, -1.0f, 0.5f, -0.5f, 1.0f}},
    };
    for (const HC& c : hcs) {
        std::string detail;
        if (!check_case(c.B, c.N, 0, true, c.v, detail)) {
            fprintf(stderr, "hadamard B=%d N=%d: %s\n", c.B, c.N, detail.c_str());
            return 1;
        }
    }
    struct RC {
        int B, N;
        unsigned seed;
    };
    const RC rcs[] = {
        {4, 16, 1}, {2, 8, 2}, {8, 32, 3}, {32, 128, 4}, {4, 1024, 5}, {1000, 64, 6},
        {256, 2048, 7},
    };
    for (const RC& c : rcs) {
        std::string detail;
        if (!check_case(c.B, c.N, c.seed, false, {}, detail)) {
            fprintf(stderr, "hadamard B=%d N=%d: %s\n", c.B, c.N, detail.c_str());
            return 1;
        }
    }
    // all-zeros case
    {
        std::vector<float> z((size_t)4 * 16, 0.0f);
        std::string detail;
        if (!check_case(4, 16, 0, true, z, detail)) {
            fprintf(stderr, "hadamard zeros: %s\n", detail.c_str());
            return 1;
        }
    }
    return 0;
}
