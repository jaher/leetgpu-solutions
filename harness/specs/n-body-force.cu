// Spec: N-Body Force (medium)
// LeetGPU challenge 101: forces[i] = sum_k m_k*(p_k-p_i)/(|r|^2+eps^2)^1.5,
// eps=1e-3, all k in 0..N-1 (self term is zero-vector). tol 1e-2.
// Perf: N=8192.
// Signature: solve(const float* positions, const float* masses,
//                  float* forces, int N)
#include "../spec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* positions, const float* masses, float* forces, int N);

namespace {

void reference(const std::vector<float>& pos, const std::vector<float>& m,
               std::vector<float>& out, int N) {
    out.assign((size_t)N * 3, 0.0f);
    const double eps = 1e-3;
    for (int i = 0; i < N; i++) {
        double fx = 0, fy = 0, fz = 0;
        for (int k = 0; k < N; k++) {
            double rx = pos[(size_t)k * 3] - pos[(size_t)i * 3];
            double ry = pos[(size_t)k * 3 + 1] - pos[(size_t)i * 3 + 1];
            double rz = pos[(size_t)k * 3 + 2] - pos[(size_t)i * 3 + 2];
            double d2 = rx * rx + ry * ry + rz * rz + eps * eps;
            double denom = d2 * std::sqrt(d2);
            fx += m[k] * rx / denom;
            fy += m[k] * ry / denom;
            fz += m[k] * rz / denom;
        }
        out[(size_t)i * 3] = (float)fx;
        out[(size_t)i * 3 + 1] = (float)fy;
        out[(size_t)i * 3 + 2] = (float)fz;
    }
}

bool check(int N, unsigned seed, bool handmade, std::vector<float> hp = {},
           std::vector<float> hm = {}, std::string& detail = *(new std::string())) {
    std::vector<float> pos, mass;
    if (handmade) {
        pos = hp;
        mass = hm;
    } else {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> up(-5.0f, 5.0f);
        std::uniform_real_distribution<float> um(0.5f, 2.0f);
        pos.resize((size_t)N * 3);
        mass.resize(N);
        for (auto& v : pos) v = up(rng);
        for (auto& v : mass) v = um(rng);
    }
    size_t n3 = (size_t)N * 3;
    float* dP = cuda_malloc_f(n3);
    float* dM = cuda_malloc_f(N);
    float* dF = cuda_malloc_f(n3);
    upload_f(dP, pos);
    upload_f(dM, mass);

    solve(dP, dM, dF, N);
    cuda_sync();

    std::vector<float> href, got(n3);
    reference(pos, mass, href, N);
    cuda_memcpy_d2h(got.data(), dF, n3 * sizeof(float));
    bool ok = compare_f(dF, href.data(), n3, 1e-2f, 1e-2f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    // upstream functional tests
    struct HC {
        int N;
        std::vector<float> p, m;
    };
    const HC hcs[] = {
        {1, {1, 2, 3}, {1.5f}},
        {2, {-3, 0, 0, 0, 0, 0}, {1, 2}},
        {3, {-1, 2, 0.5f, 0, 0, 0, 2.5f, -1.5f, 1}, {3, 0.5f, 2}},
        {4, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {1, 2, 3, 4}},
    };
    for (const HC& c : hcs) {
        std::string detail;
        if (!check(c.N, 0, true, c.p, c.m, detail)) {
            fprintf(stderr, "n-body N=%d: %s\n", c.N, detail.c_str());
            return 1;
        }
    }
    const int sizes[] = {2, 16, 256, 30, 100, 255, 1024};
    for (int idx = 0; idx < 7; idx++) {
        std::string detail;
        if (!check(sizes[idx], idx + 1, false, {}, {}, detail)) {
            fprintf(stderr, "n-body N=%d: %s\n", sizes[idx], detail.c_str());
            return 1;
        }
    }
    return 0;
}
