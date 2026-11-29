// Spec: Fast Fourier Transform (hard)
// LeetGPU challenge 39: 1-D complex FFT, interleaved re/im fp32, N up to
// 262144 (2^18), no cuFFT. Tolerance 1e-3 abs + 1e-3 rel (statement).
// Reference: naive O(N^2) DFT in double on CPU (N=262144 -> 6.9e10 ops — too
// slow; use double-precision iterative FFT reference on CPU instead, which
// agrees with DFT to ~1e-12; kernel vs CPU-FFT at 1e-3 tolerance is safe).
// Perf: N=262144.
// Signature: solve(signal, spectrum, N)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <complex>
#include <math_constants.h>

extern "C" void solve(const float* signal, float* spectrum, int n);

// CPU double iterative radix-2 FFT (reference)
static void cpu_fft(std::vector<std::complex<double>>& a) {
    int n = (int)a.size();
    int bits = 0;
    while ((1 << bits) < n) bits++;
    for (int i = 0; i < n; i++) {
        int r = 0;
        for (int b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
        if (r > i) std::swap(a[i], a[r]);
    }
    for (int span = 1; span < n; span <<= 1) {
        for (int start = 0; start < n; start += span << 1) {
            for (int m = 0; m < span; m++) {
                double ang = -M_PI * m / span;
                std::complex<double> w(cos(ang), sin(ang));
                std::complex<double> u = a[start + m];
                std::complex<double> t = a[start + m + span] * w;
                a[start + m] = u + t;
                a[start + m + span] = u - t;
            }
        }
    }
}

static bool run_case(const std::vector<float>& sig, int n, const char* tag) {
    int* d_in = (int*)cuda_malloc_f((size_t)n * 2);
    int* d_out = (int*)cuda_malloc_f((size_t)n * 2);
    std::vector<float> g((size_t)n * 2, 777.0f);
    cuda_memcpy_h2d(d_out, g.data(), (size_t)n * 2 * 4);
    cuda_memcpy_h2d(d_in, sig.data(), (size_t)n * 2 * 4);
    solve((float*)d_in, (float*)d_out, n);
    cuda_sync();
    std::vector<std::complex<double>> a(n);
    for (int i = 0; i < n; i++) a[i] = std::complex<double>(sig[2*i], sig[2*i+1]);
    cpu_fft(a);
    std::vector<float> got((size_t)n * 2);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)n * 2 * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (int i = 0; i < n; i++) {
        float dr = fabsf(got[2*i] - (float)a[i].real());
        float di = fabsf(got[2*i+1] - (float)a[i].imag());
        float mag = (float)std::abs(a[i]);
        float tol = 1e-3f + 1e-3f * mag;
        float d = fmaxf(dr, di);
        if (d > tol) { if (first == SIZE_MAX) first = i; bad++; if (d - tol > worst) worst = d - tol; }
    }
    bool ok = bad == 0;
    printf("%-14s N=%d: %s", tag, n, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g,%g want %g,%g worst-exc %g)", bad, first,
                    first == SIZE_MAX ? 0 : got[2*first], first == SIZE_MAX ? 0 : got[2*first+1],
                    first == SIZE_MAX ? 0 : (float)a[first].real(),
                    first == SIZE_MAX ? 0 : (float)a[first].imag(), worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(39);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // statement example 1: impulse
    {
        std::vector<float> s = {1,0, 0,0, 0,0, 0,0};
        if (!run_case(s, 4, "example1")) return 1;
    }
    // statement example 2
    {
        std::vector<float> s = {1,0, 1,0};
        if (!run_case(s, 2, "example2")) return 1;
    }
    // N=1 identity
    {
        std::vector<float> s = {3.5f, -2.0f};
        if (!run_case(s, 1, "single")) return 1;
    }
    // DC signal: all ones -> single spike at k=0
    {
        int n = 8;
        std::vector<float> s((size_t)n * 2);
        for (int i = 0; i < n; i++) { s[2*i] = 1.0f; s[2*i+1] = 0.0f; }
        if (!run_case(s, n, "dc")) return 1;
    }
    // pure cosine: x[n] = cos(2*pi*3*n/16) -> spikes at k=3 and k=13
    {
        int n = 16;
        std::vector<float> s((size_t)n * 2);
        for (int i = 0; i < n; i++) {
            s[2*i] = cosf(2.0f * CUDART_PI_F * 3.0f * i / n);
            s[2*i+1] = 0.0f;
        }
        if (!run_case(s, n, "cosine")) return 1;
    }
    // random n=1024 (smem path only)
    {
        int n = 1024;
        std::vector<float> s((size_t)n * 2);
        for (auto& v : s) v = nd(rng);
        if (!run_case(s, n, "n1024")) return 1;
    }
    // n=4096: crosses into global stages
    {
        int n = 4096;
        std::vector<float> s((size_t)n * 2);
        for (auto& v : s) v = nd(rng);
        if (!run_case(s, n, "n4096")) return 1;
    }
    // moderate n=16384
    {
        int n = 16384;
        std::vector<float> s((size_t)n * 2);
        for (auto& v : s) v = nd(rng);
        if (!run_case(s, n, "n16384")) return 1;
    }
    // perf shape N=262144
    {
        int n = 262144;
        std::vector<float> s((size_t)n * 2);
        for (auto& v : s) v = nd(rng);
        if (!run_case(s, n, "perf-shape")) return 1;
    }
    printf("fast-fourier-transform: all ok\n");
    return 0;
}
