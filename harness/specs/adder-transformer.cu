// Spec: Adder Transformer (medium)
// LeetGPU challenge 76: batched autoregressive decode, hidden=2 10-param transformer.
// The 5-step iteration is fully specified math — GPU must match a double-precision
// CPU implementation of the same equations. Tolerance 2e-3 (fp32 chain through
// softmax/RoPE).
// Perf: batch=100000.
// Signature: solve(prompts, output, weights, batch_size)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const int* prompts, float* output, const float* weights, int batch_size);

static void ref_decode(const std::vector<int>& prompts, const std::vector<float>& wf,
                       std::vector<float>& out, int batch_size) {
    const double w0 = wf[0], w1 = wf[1], q0 = wf[2], q1 = wf[3], v0 = wf[4];
    const double a = wf[5], c = wf[6], carry = wf[7], n0w = wf[8], n1w = wf[9];
    const double om = 2.0 * M_PI / 19.0;
    const double S2 = log(10.0) / (sqrt(2.0) * (cos(0.3 * om) - cos(0.7 * om)));
    const double scale = (1.0 / sqrt(2.0)) * S2;
    auto unit_rms = [](double x0, double x1) {
        return 1.0 / sqrt(0.5 * (x0 * x0 + x1 * x1) + 1e-6);
    };
    auto silu = [](double x) { return x / (1.0 + exp(-x)); };
    out.assign((size_t)batch_size * 11 * 10, 0.0f);
    for (int b = 0; b < batch_size; b++) {
        double h[42][2], Kc[42][2], Vc[42][2];
        // prompt
        for (int pos = 0; pos < 31; pos++) {
            int d = prompts[(size_t)b * 31 + pos];
            double e0 = w0 - w1 * (double)d * d;
            double e1 = -(double)d;
            double inv = unit_rms(e0, e1);
            double h0 = e0 * inv, h1 = e1 * inv;
            double qr0 = h0 * q0, qr1 = h0 * q1;
            double kr0 = h0, kr1 = 0.0;
            double vr0 = h1 * v0, vr1 = 0.0;
            double qi = unit_rms(qr0, qr1), ki = unit_rms(kr0, kr1);
            double q0r = qr0 * qi, q1r = qr1 * qi, k0r = kr0 * ki, k1r = kr1 * ki;
            double cs = cos(pos * om), sn = sin(pos * om);
            double Q0 = q0r * cs - q1r * sn, Q1 = q0r * sn + q1r * cs;
            double K0 = k0r * cs - k1r * sn, K1 = k0r * sn + k1r * cs;
            Kc[pos][0] = K0; Kc[pos][1] = K1;
            Vc[pos][0] = vr0; Vc[pos][1] = vr1;
            double mx = -1e300;
            std::vector<double> sc(pos + 1);
            for (int t = 0; t <= pos; t++) {
                double s = (Q0 * Kc[t][0] + Q1 * Kc[t][1]) * scale;
                sc[t] = s;
                if (s > mx) mx = s;
            }
            double denom = 0, at0 = 0;
            for (int t = 0; t <= pos; t++) {
                double e = exp(sc[t] - mx);
                denom += e;
                at0 += e * Vc[t][0];
            }
            at0 /= denom;
            double f0 = e0, f1 = e1 + at0;
            double mn = unit_rms(f0, f1);
            double mh0 = f0 * mn, mh1 = f1 * mn;
            double g0 = mh0 * a + mh1 * c;
            double g1 = mh0 * (a - c / 1000.0) + mh1 * c;
            double mix0 = silu(g0) * mh0, mix1 = silu(g1) * mh0;
            f1 += carry * (mix1 - mix0);
            h[pos][0] = f0; h[pos][1] = f1;
        }
        // decode
        for (int step = 0; step < 11; step++) {
            int pos = 31 + step;
            double f0 = h[pos - 1][0], f1 = h[pos - 1][1];
            double inv = unit_rms(f0, f1);
            double o0 = f0 * inv * n0w, o1 = f1 * inv * n1w;
            int best = 0; double bestv = -1e300;
            for (int d = 0; d < 10; d++) {
                double v = o0 * (w0 - w1 * (double)d * d) + o1 * (-(double)d);
                out[((size_t)b * 11 + step) * 10 + d] = (float)v;
                if (v > bestv) { bestv = v; best = d; }
            }
            double e0 = w0 - w1 * (double)best * best;
            double e1 = -(double)best;
            double einv = unit_rms(e0, e1);
            double h0 = e0 * einv, h1 = e1 * einv;
            double qr0 = h0 * q0, qr1 = h0 * q1;
            double kr0 = h0, kr1 = 0.0;
            double vr0 = h1 * v0, vr1 = 0.0;
            double qi = unit_rms(qr0, qr1), ki = unit_rms(kr0, kr1);
            double q0r = qr0 * qi, q1r = qr1 * qi, k0r = kr0 * ki, k1r = kr1 * ki;
            double cs = cos(pos * om), sn = sin(pos * om);
            double Q0 = q0r * cs - q1r * sn, Q1 = q0r * sn + q1r * cs;
            double K0 = k0r * cs - k1r * sn, K1 = k0r * sn + k1r * cs;
            Kc[pos][0] = K0; Kc[pos][1] = K1;
            Vc[pos][0] = vr0; Vc[pos][1] = vr1;
            double mx = -1e300;
            std::vector<double> sc(pos + 1);
            for (int t = 0; t <= pos; t++) {
                double s = (Q0 * Kc[t][0] + Q1 * Kc[t][1]) * scale;
                sc[t] = s;
                if (s > mx) mx = s;
            }
            double denom = 0, at0 = 0;
            for (int t = 0; t <= pos; t++) {
                double e = exp(sc[t] - mx);
                denom += e;
                at0 += e * Vc[t][0];
            }
            at0 /= denom;
            double f0n = e0, f1n = e1 + at0;
            double mn = unit_rms(f0n, f1n);
            double mh0 = f0n * mn, mh1 = f1n * mn;
            double g0 = mh0 * a + mh1 * c;
            double g1 = mh0 * (a - c / 1000.0) + mh1 * c;
            double mix0 = silu(g0) * mh0, mix1 = silu(g1) * mh0;
            f1n += carry * (mix1 - mix0);
            h[pos][0] = f0n; h[pos][1] = f1n;
        }
    }
}

static bool run_case(const std::vector<int>& prompts, const std::vector<float>& weights,
                     int batch_size, const char* tag) {
    int* d_p = cuda_malloc_i((size_t)batch_size * 31);
    int* d_out = (int*)cuda_malloc_f((size_t)batch_size * 11 * 10);
    int* d_w = (int*)cuda_malloc_f(10);
    std::vector<float> g((size_t)batch_size * 11 * 10, 777.0f);
    cuda_memcpy_h2d(d_out, g.data(), (size_t)batch_size * 11 * 10 * 4);
    cuda_memcpy_h2d(d_p, prompts.data(), (size_t)batch_size * 31 * 4);
    cuda_memcpy_h2d(d_w, weights.data(), 40);
    solve((int*)d_p, (float*)d_out, (float*)d_w, batch_size);
    cuda_sync();
    std::vector<float> ref;
    ref_decode(prompts, weights, ref, batch_size);
    std::vector<float> got((size_t)batch_size * 11 * 10);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)batch_size * 11 * 10 * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 2e-3f + 2e-3f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s batch=%d: %s", tag, batch_size, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first], first == SIZE_MAX ? 0.f : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(61);
    // statement example prompts: (3,5) and (99,1)
    {
        std::vector<int> p1(31, 0), p2(31, 0);
        p1[1] = 3; p1[20] = 5;
        p2[1] = 9; p2[2] = 9; p2[20] = 1;
        std::vector<int> both(62);
        for (int i = 0; i < 31; i++) { both[i] = p1[i]; both[31 + i] = p2[i]; }
        std::vector<float> w = {0.8f, -0.05f, 1.2f, 0.7f, 1.5f, 0.9f, 0.3f, 2.0f, 1.0f, 1.0f};
        if (!run_case(both, w, 2, "example")) return 1;
    }
    // single batch
    {
        std::vector<int> p(31, 0);
        p[1] = 7; p[20] = 2;
        std::vector<float> w = {0.5f, -0.02f, 1.0f, 0.5f, 1.0f, 1.0f, 0.5f, 1.0f, 0.8f, 1.2f};
        if (!run_case(p, w, 1, "single")) return 1;
    }
    // random batch of 100 with random weights in plausible ranges
    {
        int B = 100;
        std::vector<int> p((size_t)B * 31);
        std::uniform_int_distribution<int> dgt(0, 9);
        for (auto& v : p) v = (rng() % 100 < 40) ? dgt(rng) : 0;   // sparse digits like real prompts
        std::vector<float> w = {0.8f, -0.05f, 1.2f, 0.7f, 1.5f, 0.9f, 0.3f, 2.0f, 1.0f, 1.0f};
        if (!run_case(p, w, B, "random-100")) return 1;
    }
    // perf shape
    {
        int B = 100000;
        std::vector<int> p((size_t)B * 31);
        std::uniform_int_distribution<int> dgt(0, 9);
        for (size_t b = 0; b < B; b++) {
            // random 10-digit pair encoding
            for (int i = 0; i < 31; i++) p[b * 31 + i] = 0;
            for (int i = 0; i < 10; i++) { p[b * 31 + 1 + i] = dgt(rng); p[b * 31 + 20 + i] = dgt(rng); }
        }
        std::vector<float> w = {0.8f, -0.05f, 1.2f, 0.7f, 1.5f, 0.9f, 0.3f, 2.0f, 1.0f, 1.0f};
        if (!run_case(p, w, B, "perf-100k")) return 1;
    }
    printf("adder-transformer: all ok\n");
    return 0;
}
