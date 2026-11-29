// Spec: Muon optimizer (medium)
// LeetGPU challenge 151: V = momentum*Buf + G, 5 quintic Newton-Schulz steps
// (a=3.4445, b=-4.7750, c=2.0315), X0 = V/(||V||_F + 1e-7), output = X*sqrt(max(M,N)).
// fp32 GEMM required. The 5-step iteration IS the reference (not the polar factor).
// Outputs pre-filled 777 (not zero-initialized). Tolerance 2e-3 absolute + relative
// (5 NS steps amplify fp32 differences ~O(1e-3) at M=N=1024).
// Perf: M=N=1024, momentum=0.9.
// Signature: solve(G, Buf, output, M, N, momentum)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* G, const float* Buf, float* output, int M, int N,
                      float momentum);

static void ns_reference(const std::vector<float>& G, const std::vector<float>& Buf,
                         std::vector<float>& out, int M, int N, float momentum) {
    std::vector<double> V((size_t)M * N);
    double ss = 0;
    for (int i = 0; i < M * N; i++) {
        V[i] = (double)momentum * Buf[i] + G[i];
        ss += V[i] * V[i];
    }
    double inv = 1.0 / (sqrt(ss) + 1e-7);
    std::vector<double> X((size_t)M * N);
    for (int i = 0; i < M * N; i++) X[i] = V[i] * inv;
    const double a = 3.4445, b = -4.7750, c = 2.0315;
    std::vector<double> A((size_t)M * M), B((size_t)M * M), T((size_t)M * N);
    for (int step = 0; step < 5; step++) {
        // A = X X^T (M x M)
        for (int i = 0; i < M; i++)
            for (int j = 0; j < M; j++) {
                double s = 0;
                for (int k = 0; k < N; k++) s += X[(size_t)i * N + k] * X[(size_t)j * N + k];
                A[(size_t)i * M + j] = s;
            }
        // B = b*A + c*A^2
        for (int i = 0; i < M * M; i++) {
            double a2 = 0;
            // A^2 row i col i? A^2 = A*A full matrix
            B[i] = 0;  // computed below
        }
        for (int i = 0; i < M; i++)
            for (int j = 0; j < M; j++) {
                double s = 0;
                for (int k = 0; k < M; k++) s += A[(size_t)i * M + k] * A[(size_t)k * M + j];
                B[(size_t)i * M + j] = b * A[(size_t)i * M + j] + c * s;
            }
        // T = B X
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++) {
                double s = 0;
                for (int k = 0; k < M; k++) s += B[(size_t)i * M + k] * X[(size_t)k * N + j];
                T[(size_t)i * N + j] = s;
            }
        for (int i = 0; i < M * N; i++) X[i] = a * X[i] + T[i];
    }
    double scale = sqrt((double)(M > N ? M : N));
    out.resize((size_t)M * N);
    for (int i = 0; i < M * N; i++) out[i] = (float)(X[i] * scale);
}

static bool run_case(const std::vector<float>& G, const std::vector<float>& Buf,
                     int M, int N, float momentum, const char* tag) {
    int* d_G = (int*)cuda_malloc_f((size_t)M * N);
    int* d_B = (int*)cuda_malloc_f((size_t)M * N);
    int* d_out = (int*)cuda_malloc_f((size_t)M * N);
    std::vector<float> g((size_t)M * N, 777.0f);
    cuda_memcpy_h2d(d_out, g.data(), (size_t)M * N * 4);
    cuda_memcpy_h2d(d_G, G.data(), (size_t)M * N * 4);
    cuda_memcpy_h2d(d_B, Buf.data(), (size_t)M * N * 4);
    solve((float*)d_G, (float*)d_B, (float*)d_out, M, N, momentum);
    cuda_sync();
    std::vector<float> ref;
    ns_reference(G, Buf, ref, M, N, momentum);
    std::vector<float> got((size_t)M * N);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)M * N * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 2e-3f + 2e-3f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s M=%d N=%d mom=%g: %s", tag, M, N, momentum, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first], first == SIZE_MAX ? 0.f : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(53);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // statement example (hand-checked against the published output)
    {
        std::vector<float> G = {0.5f, -1.0f, 2.0f, 1.0f, 0.0f, -0.5f};
        std::vector<float> Buf = {0.1f, 0.2f, 0.0f, -0.3f, 0.4f, 0.1f};
        std::vector<float> want = {0.5427371f, -0.4092258f, 1.1156158f,
                                   1.7146817f, 0.5666907f, -0.3777507f};
        int* d_G = (int*)cuda_malloc_f(6); int* d_B = (int*)cuda_malloc_f(6);
        int* d_out = (int*)cuda_malloc_f(6);
        std::vector<float> g6(6, 777.0f);
        cuda_memcpy_h2d(d_out, g6.data(), 24);
        cuda_memcpy_h2d(d_G, G.data(), 24); cuda_memcpy_h2d(d_B, Buf.data(), 24);
        solve((float*)d_G, (float*)d_B, (float*)d_out, 2, 3, 0.9f);
        cuda_sync();
        std::vector<float> got(6);
        cuda_memcpy_d2h(got.data(), d_out, 24);
        bool ok = true;
        for (int i = 0; i < 6; i++)
            if (fabsf(got[i] - want[i]) > 1e-5f) { printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false; }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // all-zero inputs (X0 = 0/(0+1e-7) = 0; NS steps keep zero)
    {
        int M = 4, N = 4;
        std::vector<float> z((size_t)M * N, 0.0f);
        if (!run_case(z, z, M, N, 0.9f, "all-zero")) return 1;
    }
    // 1e-8 magnitudes
    {
        int M = 3, N = 5;
        std::vector<float> G((size_t)M * N), Buf((size_t)M * N);
        for (auto& v : G) v = 1e-8f * nd(rng);
        for (auto& v : Buf) v = 1e-8f * nd(rng);
        if (!run_case(G, Buf, M, N, 0.9f, "tiny-1e8")) return 1;
    }
    // tiny square
    {
        int M = 2, N = 2;
        std::vector<float> G((size_t)M * N), Buf((size_t)M * N);
        for (auto& v : G) v = nd(rng);
        for (auto& v : Buf) v = nd(rng);
        if (!run_case(G, Buf, M, N, 0.9f, "2x2")) return 1;
    }
    // rectangular tall and wide
    {
        int M = 8, N = 3;
        std::vector<float> G((size_t)M * N), Buf((size_t)M * N);
        for (auto& v : G) v = nd(rng);
        for (auto& v : Buf) v = nd(rng);
        if (!run_case(G, Buf, M, N, 0.5f, "tall-8x3")) return 1;
        if (!run_case(Buf, G, 3, 8, 0.5f, "wide-3x8")) return 1;
    }
    // momentum 0
    {
        int M = 5, N = 7;
        std::vector<float> G((size_t)M * N), Buf((size_t)M * N);
        for (auto& v : G) v = nd(rng);
        for (auto& v : Buf) v = nd(rng);
        if (!run_case(G, Buf, M, N, 0.0f, "mom0")) return 1;
    }
    // perf shape (CPU reference is O(5 * M^2 * (N + M)) = 10 * 1024^3 ≈ 1e10 — slow but
    // one-off; ~30-60s. Acceptable for a one-time verification.)
    {
        int M = 1024, N = 1024;
        std::vector<float> G((size_t)M * N), Buf((size_t)M * N);
        for (auto& v : G) v = nd(rng);
        for (auto& v : Buf) v = nd(rng);
        if (!run_case(G, Buf, M, N, 0.9f, "perf-1024")) return 1;
    }
    printf("muon-optimizer: all ok\n");
    return 0;
}
