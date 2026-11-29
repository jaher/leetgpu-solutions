// Spec: 2D FFT (medium)
// LeetGPU challenge 78: 2D DFT via row-column decomposition; interleaved re/im,
// row-major. Tolerance-based comparison (fft float error ~1e-3 at 2048 with
// __sincosf twiddles on both sides of the comparison).
// Perf: M=N=2048.
// Signature: solve(signal, spectrum, M, N)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <complex>

extern "C" void solve(const float* signal, float* spectrum, int M, int N);

typedef std::complex<double> cd;

// CPU radix-2 FFT (double precision reference)
static void fft1d(std::vector<cd>& a, bool inverse) {
    int n = (int)a.size();
    // bit-reversal
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = 2 * M_PI / len * (inverse ? 1 : -1);
        cd wl(cos(ang), sin(ang));
        for (int i = 0; i < n; i += len) {
            cd w(1);
            for (int j = 0; j < len / 2; j++) {
                cd u = a[i + j], v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wl;
            }
        }
    }
}

static void fft2d_ref(const std::vector<float>& in, std::vector<double>& out, int M, int N) {
    // rows then columns
    std::vector<std::vector<cd>> rows(M, std::vector<cd>(N));
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++)
            rows[m][n] = cd(in[2 * ((size_t)m * N + n)], in[2 * ((size_t)m * N + n) + 1]);
    for (int m = 0; m < M; m++) fft1d(rows[m], false);
    // columns
    std::vector<cd> col(M);
    std::vector<std::vector<cd>> res(N, std::vector<cd>(M));
    for (int n = 0; n < N; n++) {
        for (int m = 0; m < M; m++) col[m] = rows[m][n];
        fft1d(col, false);
        for (int m = 0; m < M; m++) res[n][m] = col[m];
    }
    out.assign((size_t)M * N * 2, 0.0);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            cd z = res[n][m];
            out[2 * ((size_t)m * N + n)] = z.real();
            out[2 * ((size_t)m * N + n) + 1] = z.imag();
        }
}

static bool run_case(const std::vector<float>& in, int M, int N, const char* tag) {
    int* d_in = (int*)cuda_malloc_f((size_t)M * N * 2);
    int* d_out = (int*)cuda_malloc_f((size_t)M * N * 2);
    cuda_memcpy_h2d(d_in, in.data(), (size_t)M * N * 2 * 4);
    solve((float*)d_in, (float*)d_out, M, N);
    cuda_sync();
    std::vector<double> ref;
    fft2d_ref(in, ref, M, N);
    std::vector<float> got((size_t)M * N * 2);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)M * N * 2 * 4);
    int bad = 0; size_t first = SIZE_MAX; double worst = 0.0;
    double tol = 5e-3 * (1.0 + (M > N ? M : N) / 256.0);
    for (size_t i = 0; i < ref.size(); i++) {
        double d = fabs((double)got[i] - ref[i]);
        double t = tol * (1.0 + 0.05 * fabs(ref[i]));
        if (d > t) { if (first == SIZE_MAX) first = i; bad++; if (d > worst) worst = d; }
    }
    bool ok = bad == 0;
    printf("%-10s M=%d N=%d: %s", tag, M, N, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first], first == SIZE_MAX ? 0.f : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // statement example: impulse -> all-ones real spectrum
    {
        std::vector<float> in(8, 0.0f);
        in[0] = 1.0f;
        int* d_in = (int*)cuda_malloc_f(8);
        int* d_out = (int*)cuda_malloc_f(8);
        cuda_memcpy_h2d(d_in, in.data(), 32);
        solve((float*)d_in, (float*)d_out, 2, 2);
        cuda_sync();
        std::vector<float> got(8);
        cuda_memcpy_d2h(got.data(), d_out, 32);
        bool ok = true;
        for (int i = 0; i < 8; i++) {
            float want = (i % 2 == 0) ? 1.0f : 0.0f;
            if (fabsf(got[i] - want) > 1e-4f) { printf("example: [%d] got %g want %g\n", i, got[i], want); ok = false; }
        }
        printf("%-10s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }

    // random small sizes (pow2)
    {
        std::vector<float> in((size_t)4 * 4 * 2); for (auto& x : in) x = dist(rng);
        if (!run_case(in, 4, 4, "4x4")) return 1;
        std::vector<float> in2((size_t)8 * 16 * 2); for (auto& x : in2) x = dist(rng);
        if (!run_case(in2, 8, 16, "8x16")) return 1;
        std::vector<float> in3((size_t)64 * 32 * 2); for (auto& x : in3) x = dist(rng);
        if (!run_case(in3, 64, 32, "64x32")) return 1;
    }
    // larger pow2 (CPU reference still OK: 256^2 radix-2 = fast)
    {
        std::vector<float> in((size_t)256 * 256 * 2); for (auto& x : in) x = dist(rng);
        if (!run_case(in, 256, 256, "256x256")) return 1;
    }
    // perf shape
    {
        std::vector<float> in((size_t)2048 * 2048 * 2); for (auto& x : in) x = dist(rng);
        if (!run_case(in, 2048, 2048, "perf-2048")) return 1;
    }
    printf("2d-fft: all ok\n");
    return 0;
}
