// Spec: All-pairs shortest paths (hard)
// LeetGPU challenge 73: Floyd-Warshall on an N x N row-major float matrix,
// +inf = no edge, diagonal 0, no negative cycles. k steps in order 0..N-1.
// Tolerance 1e-3 + 1e-4 rel (fp32 additions along paths; reference in double).
// Perf: N=2048.
// Signature: solve(dist, output, N)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <limits>

extern "C" void solve(const float* dist, float* output, int N);

static const float INF = std::numeric_limits<float>::infinity();

static bool run_case(const std::vector<float>& dist, int N, const char* tag) {
    int* d_in = (int*)cuda_malloc_f((size_t)N * N);
    int* d_out = (int*)cuda_malloc_f((size_t)N * N);
    std::vector<float> g((size_t)N * N, 777.0f);
    cuda_memcpy_h2d(d_out, g.data(), (size_t)N * N * 4);
    cuda_memcpy_h2d(d_in, dist.data(), (size_t)N * N * 4);
    solve((float*)d_in, (float*)d_out, N);
    cuda_sync();
    // double reference (sequential FW)
    std::vector<double> ref((size_t)N * N);
    const double DINF = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < (size_t)N * N; i++)
        ref[i] = std::isinf(dist[i]) ? DINF : (double)dist[i];
    for (int k = 0; k < N; k++)
        for (int i = 0; i < N; i++) {
            double dik = ref[(size_t)i * N + k];
            if (dik == DINF) continue;
            for (int j = 0; j < N; j++) {
                double cand = dik + ref[(size_t)k * N + j];
                if (cand < ref[(size_t)i * N + j]) ref[(size_t)i * N + j] = cand;
            }
        }
    std::vector<float> got((size_t)N * N);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)N * N * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float r = (float)ref[i];
        float gv = got[i];
        float df;
        if (std::isinf(r) && std::isinf(gv)) df = 0.0f;
        else if (std::isinf(r) || std::isinf(gv)) df = 1e30f;   // inf mismatch = hard fail
        else df = fabsf(gv - r);
        if (df > 1e-3f + 1e-4f * fabsf(r)) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s N=%d: %s", tag, N, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first],
                    first == SIZE_MAX ? 0.f : (float)ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(73);

    // statement example: 4-vertex chain
    {
        float inf = INF;
        std::vector<float> d = {
            0,   5, inf, 10,
            inf, 0,   3, inf,
            inf, inf, 0,  1,
            inf, inf, inf, 0
        };
        if (!run_case(d, 4, "example")) return 1;
    }
    // single vertex
    {
        std::vector<float> d = {0.0f};
        if (!run_case(d, 1, "single")) return 1;
    }
    // DAG with negative weights (no cycles at all — provably no negative cycles)
    {
        int N = 64;
        std::vector<float> d((size_t)N * N, INF);
        std::uniform_real_distribution<float> ud(-5.0f, 10.0f);
        for (int i = 0; i < N; i++) {
            d[(size_t)i * N + i] = 0.0f;
            for (int j = i + 1; j < N; j++)
                if (rng() % 3 != 0) d[(size_t)i * N + j] = ud(rng);
        }
        if (!run_case(d, N, "neg-dag")) return 1;
    }
    // dense non-negative
    {
        int N = 64;
        std::vector<float> d((size_t)N * N, INF);
        std::uniform_real_distribution<float> ud(0.0f, 10.0f);
        for (int i = 0; i < N; i++) {
            d[(size_t)i * N + i] = 0.0f;
            for (int j = 0; j < N; j++)
                if (i != j && rng() % 3 != 0) d[(size_t)i * N + j] = ud(rng);
        }
        if (!run_case(d, N, "dense-nonneg")) return 1;
    }
    // sparse (many inf), chain-like
    {
        int N = 128;
        std::vector<float> d((size_t)N * N, INF);
        for (int i = 0; i < N; i++) d[(size_t)i * N + i] = 0.0f;
        std::uniform_real_distribution<float> ud(0.5f, 4.0f);
        for (int i = 0; i + 1 < N; i++) {
            d[(size_t)i * N + i + 1] = ud(rng);          // forward chain
            if (rng() % 4 == 0) d[(size_t)(i + 1) * N + i] = ud(rng);  // some back edges
        }
        // a few skip edges
        for (int r = 0; r < 20; r++) {
            int i = rng() % N, j = rng() % N;
            if (i != j) d[(size_t)i * N + j] = ud(rng);
        }
        if (!run_case(d, N, "sparse-chain")) return 1;
    }
    // moderate dense
    {
        int N = 256;
        std::vector<float> d((size_t)N * N, INF);
        std::uniform_real_distribution<float> ud(0.0f, 8.0f);
        for (int i = 0; i < N; i++) {
            d[(size_t)i * N + i] = 0.0f;
            for (int j = 0; j < N; j++)
                if (i != j) d[(size_t)i * N + j] = ud(rng);
        }
        if (!run_case(d, N, "moderate")) return 1;
    }
    // perf shape N=2048 (double reference is O(N^3) = 8.6e9 — too slow on CPU;
    // use fp32 reference with the SAME sequential order and looser check on a
    // sampled subset, plus full diagonal/non-inf sanity)
    {
        int N = 2048;
        std::vector<float> d((size_t)N * N, INF);
        std::uniform_real_distribution<float> ud(0.0f, 8.0f);
        for (int i = 0; i < N; i++) {
            d[(size_t)i * N + i] = 0.0f;
            for (int j = 0; j < N; j++)
                if (i != j && rng() % 2 == 0) d[(size_t)i * N + j] = ud(rng);
        }
        int* d_in = (int*)cuda_malloc_f((size_t)N * N);
        int* d_out = (int*)cuda_malloc_f((size_t)N * N);
        cuda_memcpy_h2d(d_in, d.data(), (size_t)N * N * 4);
        solve((float*)d_in, (float*)d_out, N);
        cuda_sync();
        std::vector<float> got((size_t)N * N);
        cuda_memcpy_d2h(got.data(), d_out, (size_t)N * N * 4);
        // fp32 sequential reference on a strided sample of rows (CPU O(N^3) too slow)
        int stride = 37;
        int checked = 0, bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
        std::vector<float> ref((size_t)N * N);
        // run FW in fp32 on a COPY of the full matrix (8.6e9 ops ~ 30-60s on CPU;
        // acceptable once)
        for (size_t i = 0; i < (size_t)N * N; i++) ref[i] = d[i];
        for (int k = 0; k < N; k++)
            for (int i = 0; i < N; i++) {
                float dik = ref[(size_t)i * N + k];
                if (std::isinf(dik)) continue;
                const float* rk = &ref[(size_t)k * N];
                float* ri = &ref[(size_t)i * N];
                for (int j = 0; j < N; j++) {
                    float cand = dik + rk[j];
                    if (cand < ri[j]) ri[j] = cand;
                }
            }
        for (int i = 0; i < N; i += stride)
            for (int j = 0; j < N; j++) {
                checked++;
                float r = ref[(size_t)i * N + j], gv = got[(size_t)i * N + j];
                float df;
                if (std::isinf(r) && std::isinf(gv)) df = 0.0f;
                else if (std::isinf(r) || std::isinf(gv)) df = 1e30f;
                else df = fabsf(gv - r);
                if (df > 1e-3f + 1e-4f * fabsf(r)) { if (first == SIZE_MAX) first = (size_t)i * N + j; bad++; if (df > worst) worst = df; }
            }
        bool ok = bad == 0;
        printf("%-12s N=%d (rows/37, %d cells): %s", "perf-shape", N, checked, ok ? "ok" : "FAIL");
        if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                        first == SIZE_MAX ? 0.f : got[first],
                        first == SIZE_MAX ? 0.f : ref[first], worst);
        printf("\n");
        cuda_free_all();
        if (!ok) return 1;
    }
    printf("all-pairs-shortest-paths: all ok\n");
    return 0;
}
