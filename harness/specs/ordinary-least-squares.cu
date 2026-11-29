// Spec: Ordinary Least Squares (medium)
// LeetGPU challenge 33: beta = (X^T X)^{-1} X^T y, X (n,F) full rank, F <= 1000.
// Tolerance 1e-2 absolute + 1e-2 relative (statement-mandated).
// Reference: fp64 normal equations on CPU (Gaussian elimination), compared to
// the kernel's fp64 Gram + Cholesky — both fp64, so tolerance is generous.
// Perf: F=32, n=32 (statement perf shape — tiny).
// Signature: solve(x, y, beta, n_samples, n_features)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* x, const float* y, float* beta,
                      int n_samples, int n_features);

// CPU fp64 OLS via Gaussian elimination with partial pivoting on the
// augmented system [X^T X | X^T y]
static void cpu_ols(const std::vector<float>& X, const std::vector<float>& y,
                    int n, int F, std::vector<double>& beta) {
    std::vector<double> A((size_t)F * (F + 1));
    for (int i = 0; i < F; i++) {
        for (int j = 0; j < F; j++) {
            double s = 0;
            for (int k = 0; k < n; k++)
                s += (double)X[(size_t)k * F + i] * X[(size_t)k * F + j];
            A[(size_t)i * (F + 1) + j] = s;
        }
        double s = 0;
        for (int k = 0; k < n; k++) s += (double)X[(size_t)k * F + i] * y[k];
        A[(size_t)i * (F + 1) + F] = s;
    }
    for (int col = 0; col < F; col++) {
        int piv = col;
        for (int r = col + 1; r < F; r++)
            if (fabs(A[(size_t)r * (F + 1) + col]) > fabs(A[(size_t)piv * (F + 1) + col])) piv = r;
        if (piv != col)
            for (int j = col; j <= F; j++)
                std::swap(A[(size_t)col * (F + 1) + j], A[(size_t)piv * (F + 1) + j]);
        for (int r = col + 1; r < F; r++) {
            double f = A[(size_t)r * (F + 1) + col] / A[(size_t)col * (F + 1) + col];
            for (int j = col; j <= F; j++)
                A[(size_t)r * (F + 1) + j] -= f * A[(size_t)col * (F + 1) + j];
        }
    }
    beta.assign(F, 0.0);
    for (int i = F - 1; i >= 0; i--) {
        double s = A[(size_t)i * (F + 1) + F];
        for (int j = i + 1; j < F; j++) s -= A[(size_t)i * (F + 1) + j] * beta[j];
        beta[i] = s / A[(size_t)i * (F + 1) + i];
    }
}

static bool run_case(const std::vector<float>& X, const std::vector<float>& y,
                     int n, int F, const char* tag) {
    int* d_x = (int*)cuda_malloc_f((size_t)n * F);
    int* d_y = (int*)cuda_malloc_f(n);
    int* d_b = (int*)cuda_malloc_f(F);
    cuda_memcpy_h2d(d_x, X.data(), (size_t)n * F * 4);
    cuda_memcpy_h2d(d_y, y.data(), n * 4);
    solve((float*)d_x, (float*)d_y, (float*)d_b, n, F);
    cuda_sync();
    std::vector<double> ref;
    cpu_ols(X, y, n, F, ref);
    std::vector<float> got(F);
    cuda_memcpy_d2h(got.data(), d_b, F * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (int i = 0; i < F; i++) {
        float df = fabsf(got[i] - (float)ref[i]);
        if (df > 1e-2f + 1e-2f * fabsf((float)ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s n=%d F=%d: %s", tag, n, F, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first],
                    first == SIZE_MAX ? 0.f : (float)ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(33);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // statement example (hand-checked: X 5x3, y with beta ~ [14, 29, 61])
    {
        int n = 5, F = 3;
        std::vector<float> X = {
            -0.23f, -0.23f, 1.52f,
             0.77f, -0.47f, 1.58f,
            -0.14f,  0.65f, 0.5f,
            -1.91f, -1.72f, 0.24f,
            -0.46f, -0.47f, 0.54f
        };
        std::vector<float> y = {83.01f, 93.4f, 47.33f, -62.22f, 13.06f};
        if (!run_case(X, y, n, F, "example")) return 1;
    }
    // F=1, n=1: beta = y/x
    {
        int n = 1, F = 1;
        std::vector<float> X = {2.0f}, y = {6.0f};
        if (!run_case(X, y, n, F, "single")) return 1;
    }
    // well-conditioned: y = X·true_beta + small noise
    {
        int n = 256, F = 8;
        std::vector<float> tb = {1.5f, -2.0f, 0.5f, 3.0f, -1.0f, 0.25f, 2.0f, -0.75f};
        std::vector<float> X((size_t)n * F), y(n);
        for (int k = 0; k < n; k++) {
            double acc = 0;
            for (int j = 0; j < F; j++) {
                float v = nd(rng);
                X[(size_t)k * F + j] = v;
                acc += (double)v * tb[j];
            }
            y[k] = (float)acc + 0.01f * nd(rng);
        }
        if (!run_case(X, y, n, F, "well-cond")) return 1;
    }
    // larger F=128, n=4096
    {
        int n = 4096, F = 128;
        std::vector<float> X((size_t)n * F), y(n);
        for (auto& v : X) v = nd(rng);
        std::vector<float> tb(F);
        for (auto& v : tb) v = nd(rng);
        for (int k = 0; k < n; k++) {
            double acc = 0;
            for (int j = 0; j < F; j++) acc += (double)X[(size_t)k * F + j] * tb[j];
            y[k] = (float)acc;
        }
        if (!run_case(X, y, n, F, "F128")) return 1;
    }
    // perf shape F=32, n=32
    {
        int n = 32, F = 32;
        std::vector<float> X((size_t)n * F), y(n);
        for (auto& v : X) v = nd(rng);
        for (auto& v : y) v = nd(rng);
        if (!run_case(X, y, n, F, "perf-shape")) return 1;
    }
    // stress: F=1000 (max), n=2000 — CPU ref O(F^3) = 1e9 fp64 ~ 10-30s, once
    {
        int n = 2000, F = 1000;
        std::vector<float> X((size_t)n * F), y(n);
        for (auto& v : X) v = nd(rng);
        std::vector<float> tb(F);
        for (auto& v : tb) v = 0.5f * nd(rng);
        for (int k = 0; k < n; k++) {
            double acc = 0;
            for (int j = 0; j < F; j++) acc += (double)X[(size_t)k * F + j] * tb[j];
            y[k] = (float)acc;
        }
        if (!run_case(X, y, n, F, "F1000")) return 1;
    }
    printf("ordinary-least-squares: all ok\n");
    return 0;
}
