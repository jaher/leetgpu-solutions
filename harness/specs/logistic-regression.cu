// Spec: Logistic regression (medium)
// LeetGPU challenge 34: maximize log-likelihood; Newton/IRLS reference.
// Tolerance 1e-2 + 1e-2 rel (statement-mandated). Reference: CPU fp64 IRLS
// with the same Newton equations (independent implementation).
// Perf: F=8, n=16 (tiny).
// Signature: solve(x, y, beta, n_samples, n_features)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* x, const float* y, float* beta,
                      int n_samples, int n_features);

static double sig(double z) { return 1.0 / (1.0 + exp(-z)); }

// CPU fp64 Newton-IRLS with Gaussian elimination solve
static void cpu_lr(const std::vector<float>& X, const std::vector<float>& y,
                   int n, int F, std::vector<double>& beta) {
    beta.assign(F, 0.0);
    std::vector<double> p(n), w(n);
    for (int it = 0; it < 100; it++) {
        for (int i = 0; i < n; i++) {
            double z = 0;
            for (int j = 0; j < F; j++) z += (double)X[(size_t)i * F + j] * beta[j];
            p[i] = sig(z);
            w[i] = p[i] * (1.0 - p[i]);
        }
        std::vector<double> g(F, 0.0), H((size_t)F * F, 0.0);
        for (int j = 0; j < F; j++) {
            for (int i = 0; i < n; i++)
                g[j] += (double)X[(size_t)i * F + j] * (p[i] - y[i]);
            for (int jj = 0; jj < F; jj++)
                for (int i = 0; i < n; i++)
                    H[(size_t)j * F + jj] += (double)X[(size_t)i * F + j] * w[i] *
                                             (double)X[(size_t)i * F + jj];
        }
        // solve H d = g (Gaussian elimination, partial pivot)
        std::vector<double> A((size_t)F * (F + 1));
        for (int i = 0; i < F; i++) {
            for (int j = 0; j < F; j++) A[(size_t)i * (F + 1) + j] = H[(size_t)i * F + j];
            A[(size_t)i * (F + 1) + F] = g[i];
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
        std::vector<double> d(F, 0.0);
        double nd = 0;
        for (int i = F - 1; i >= 0; i--) {
            double s = A[(size_t)i * (F + 1) + F];
            for (int j = i + 1; j < F; j++) s -= A[(size_t)i * (F + 1) + j] * d[j];
            d[i] = s / A[(size_t)i * (F + 1) + i];
            if (fabs(d[i]) > nd) nd = fabs(d[i]);
        }
        for (int j = 0; j < F; j++) beta[j] -= d[j];
        if (nd < 1e-9) break;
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
    cpu_lr(X, y, n, F, ref);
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
    std::mt19937 rng(34);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // statement example
    {
        int n = 8, F = 2;
        std::vector<float> X = {
             2.0f,  1.0f,  1.0f,  2.0f,  3.0f,  3.0f,  1.5f,  2.5f,
            -1.0f, -2.0f, -2.0f, -1.0f, -1.5f, -2.5f, -3.0f, -3.0f
        };
        std::vector<float> y = {1, 1, 1, 0, 0, 0, 1, 0};
        if (!run_case(X, y, n, F, "example")) return 1;
    }
    // single feature, single sample: beta -> sign-driven large magnitude
    {
        int n = 1, F = 1;
        std::vector<float> X = {2.0f}, y = {1.0f};
        if (!run_case(X, y, n, F, "single")) return 1;
    }
    // well-separated synthetic: y = 1 if X·b_true > 0
    {
        int n = 512, F = 8;
        std::vector<float> tb = {1.0f, -2.0f, 0.5f, 1.5f, -0.5f, 2.0f, -1.0f, 0.25f};
        std::vector<float> X((size_t)n * F), y(n);
        for (int i = 0; i < n; i++) {
            double z = 0;
            for (int j = 0; j < F; j++) {
                float v = nd(rng);
                X[(size_t)i * F + j] = v;
                z += (double)v * tb[j];
            }
            // probabilistic labels (not separable — IRLS converges cleanly)
            y[i] = sig(z + 0.3 * nd(rng)) > 0.5 ? 1.0f : 0.0f;
        }
        if (!run_case(X, y, n, F, "synthetic")) return 1;
    }
    // larger: F=64, n=4096
    {
        int n = 4096, F = 64;
        std::vector<float> tb(F);
        for (auto& v : tb) v = nd(rng);
        std::vector<float> X((size_t)n * F), y(n);
        for (int i = 0; i < n; i++) {
            double z = 0;
            for (int j = 0; j < F; j++) {
                float v = nd(rng);
                X[(size_t)i * F + j] = v;
                z += (double)v * tb[j];
            }
            y[i] = sig(z) > 0.5 ? 1.0f : 0.0f;
        }
        if (!run_case(X, y, n, F, "F64")) return 1;
    }
    // perf shape F=8, n=16
    {
        int n = 16, F = 8;
        std::vector<float> X((size_t)n * F), y(n);
        for (auto& v : X) v = nd(rng);
        for (auto& v : y) v = (rng() % 2) ? 1.0f : 0.0f;
        if (!run_case(X, y, n, F, "perf-shape")) return 1;
    }
    // stress: F=128, n=4096
    {
        int n = 4096, F = 128;
        std::vector<float> tb(F);
        for (auto& v : tb) v = 0.5f * nd(rng);
        std::vector<float> X((size_t)n * F), y(n);
        for (int i = 0; i < n; i++) {
            double z = 0;
            for (int j = 0; j < F; j++) {
                float v = nd(rng);
                X[(size_t)i * F + j] = v;
                z += (double)v * tb[j];
            }
            y[i] = sig(z) > 0.5 ? 1.0f : 0.0f;
        }
        if (!run_case(X, y, n, F, "F128")) return 1;
    }
    printf("logistic-regression: all ok\n");
    return 0;
}
