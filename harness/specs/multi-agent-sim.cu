// Spec: Multi-agent flocking simulation (hard)
// LeetGPU challenge 14: one boids step — neighbor average (r=5.0 strict <,
// self excluded), v += alpha*(v_avg - v) with alpha=0.05, p += v_new.
// Reference: CPU fp32, j-ascending sum order (matches the kernel).
// Tolerance 1e-4 + 1e-4 rel (fp32 sums of up to 10k terms; statement gives
// no tolerance — use tight fp32-matching bounds).
// Perf: N=10,000 (1e8 distance evals).
// Signature: solve(agents, agents_next, N)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* agents, float* agents_next, int n);

static bool run_case(const std::vector<float>& ag, int n, const char* tag) {
    int* d_in = (int*)cuda_malloc_f((size_t)n * 4);
    int* d_out = (int*)cuda_malloc_f((size_t)n * 4);
    std::vector<float> g((size_t)n * 4, 777.0f);
    cuda_memcpy_h2d(d_out, g.data(), (size_t)n * 4 * 4);
    cuda_memcpy_h2d(d_in, ag.data(), (size_t)n * 4 * 4);
    solve((float*)d_in, (float*)d_out, n);
    cuda_sync();
    // CPU reference
    std::vector<float> ref((size_t)n * 4);
    for (int i = 0; i < n; i++) {
        float x = ag[4*i], y = ag[4*i+1], vx = ag[4*i+2], vy = ag[4*i+3];
        float sx = 0, sy = 0;
        int cnt = 0;
        for (int j = 0; j < n; j++) {
            if (j == i) continue;
            float ddx = x - ag[4*j], ddy = y - ag[4*j+1];
            if (sqrtf(ddx*ddx + ddy*ddy) < 5.0f) {
                sx += ag[4*j+2];
                sy += ag[4*j+3];
                cnt++;
            }
        }
        float avx, avy;
        if (cnt > 0) { avx = sx / (float)cnt; avy = sy / (float)cnt; }
        else { avx = vx; avy = vy; }
        float nvx = vx + 0.05f * (avx - vx);
        float nvy = vy + 0.05f * (avy - vy);
        ref[4*i] = x + nvx;
        ref[4*i+1] = y + nvy;
        ref[4*i+2] = nvx;
        ref[4*i+3] = nvy;
    }
    std::vector<float> got((size_t)n * 4);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)n * 4 * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 1e-4f + 1e-4f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-14s N=%d: %s", tag, n, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0 : got[first], first == SIZE_MAX ? 0 : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(14);
    std::uniform_real_distribution<float> ud(-20.0f, 20.0f);
    std::uniform_real_distribution<float> vd(-2.0f, 2.0f);

    // statement example: two agents exactly at r=5.0 (boundary — NOT neighbors)
    {
        std::vector<float> ag = {0,0,1,0, 3,4,0,-1};
        if (!run_case(ag, 2, "example")) return 1;
    }
    // two agents just inside radius
    {
        std::vector<float> ag = {0,0,1,0, 3,3.9f,0,-1};
        if (!run_case(ag, 2, "in-radius")) return 1;
    }
    // single agent (no neighbors — v_avg = v_i path)
    {
        std::vector<float> ag = {7, -3, 0.5f, 2.0f};
        if (!run_case(ag, 1, "single")) return 1;
    }
    // dense cluster (many neighbors — averaging precision)
    {
        int n = 64;
        std::vector<float> ag((size_t)n * 4);
        for (int i = 0; i < n; i++) {
            ag[4*i] = ud(rng) * 0.1f;
            ag[4*i+1] = ud(rng) * 0.1f;
            ag[4*i+2] = vd(rng);
            ag[4*i+3] = vd(rng);
        }
        if (!run_case(ag, n, "dense")) return 1;
    }
    // mixed: half clustered at origin, half far away
    {
        int n = 128;
        std::vector<float> ag((size_t)n * 4);
        for (int i = 0; i < n; i++) {
            if (i < n/2) {
                ag[4*i] = ud(rng) * 0.5f;
                ag[4*i+1] = ud(rng) * 0.5f;
            } else {
                ag[4*i] = ud(rng) + 100.0f;
                ag[4*i+1] = ud(rng) + 100.0f;
            }
            ag[4*i+2] = vd(rng);
            ag[4*i+3] = vd(rng);
        }
        if (!run_case(ag, n, "mixed")) return 1;
    }
    // moderate n=1000
    {
        int n = 1000;
        std::vector<float> ag((size_t)n * 4);
        for (int i = 0; i < n; i++) {
            ag[4*i] = ud(rng); ag[4*i+1] = ud(rng);
            ag[4*i+2] = vd(rng); ag[4*i+3] = vd(rng);
        }
        if (!run_case(ag, n, "moderate")) return 1;
    }
    // perf shape n=10000
    {
        int n = 10000;
        std::vector<float> ag((size_t)n * 4);
        for (int i = 0; i < n; i++) {
            ag[4*i] = ud(rng); ag[4*i+1] = ud(rng);
            ag[4*i+2] = vd(rng); ag[4*i+3] = vd(rng);
        }
        if (!run_case(ag, n, "perf-shape")) return 1;
    }
    printf("multi-agent-sim: all ok\n");
    return 0;
}
