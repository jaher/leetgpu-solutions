// Spec: Fused MoE SwiGLU (hard)
// LeetGPU challenge 130: grouped expert MLP with SiLU gating and weighted combine.
// output[t] = sum_k w_tk * (SiLU(x Wg_e) o (x Wu_e)) Wd_e. Tolerance 2e-3 relative
// (fp32 GEMM chains; atomicAdd combine order varies).
// Perf: T=4096, H=1024, I=1408, E=16, K=2.
// Signature: solve(x, topk_ids, topk_weights, w_gate, w_up, w_down, output, T, H, I, E, K)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* x, const int* topk_ids, const float* topk_weights,
                      const float* w_gate, const float* w_up, const float* w_down, float* output,
                      int T, int H, int I, int E, int K);

static bool run_case(const std::vector<float>& x, const std::vector<int>& ids,
                     const std::vector<float>& ws, const std::vector<float>& wg,
                     const std::vector<float>& wu, const std::vector<float>& wd,
                     int T, int H, int I, int E, int K, const char* tag) {
    int* d_x = (int*)cuda_malloc_f((size_t)T * H);
    int* d_ids = cuda_malloc_i((size_t)T * K);
    int* d_ws = (int*)cuda_malloc_f((size_t)T * K);
    int* d_wg = (int*)cuda_malloc_f((size_t)E * H * I);
    int* d_wu = (int*)cuda_malloc_f((size_t)E * H * I);
    int* d_wd = (int*)cuda_malloc_f((size_t)E * I * H);
    int* d_out = (int*)cuda_malloc_f((size_t)T * H);
    std::vector<float> g((size_t)T * H, 777.0f);
    cuda_memcpy_h2d(d_out, g.data(), (size_t)T * H * 4);
    cuda_memcpy_h2d(d_x, x.data(), (size_t)T * H * 4);
    cuda_memcpy_h2d(d_ids, ids.data(), (size_t)T * K * 4);
    cuda_memcpy_h2d(d_ws, ws.data(), (size_t)T * K * 4);
    cuda_memcpy_h2d(d_wg, wg.data(), (size_t)E * H * I * 4);
    cuda_memcpy_h2d(d_wu, wu.data(), (size_t)E * H * I * 4);
    cuda_memcpy_h2d(d_wd, wd.data(), (size_t)E * I * H * 4);
    solve((float*)d_x, (int*)d_ids, (float*)d_ws, (float*)d_wg, (float*)d_wu, (float*)d_wd,
          (float*)d_out, T, H, I, E, K);
    cuda_sync();
    // fp32 reference: matches the kernel's precision profile (a double reference is
    // STRICTER than the platform's fp32-vs-fp32 comparison — the 3-GEMM chain with
    // ~1e4-magnitude intermediates carries ~0.2 absolute fp32 noise the kernel and
    // an fp32 reference share)
    std::vector<float> ref((size_t)T * H, 0.0f);
    std::vector<float> gate(I), up(I), hid(I);
    for (int t = 0; t < T; t++) {
        for (int kk = 0; kk < K; kk++) {
            int e = ids[(size_t)t * K + kk];
            float w = ws[(size_t)t * K + kk];
            for (int i = 0; i < I; i++) {
                float sg = 0, su = 0;
                for (int hh = 0; hh < H; hh++) {
                    float xv = x[(size_t)t * H + hh];
                    sg += xv * wg[((size_t)e * H + hh) * I + i];
                    su += xv * wu[((size_t)e * H + hh) * I + i];
                }
                float silu = sg / (1.0f + expf(-sg));
                hid[i] = silu * su;
            }
            for (int hh = 0; hh < H; hh++) {
                float s = 0;
                for (int i = 0; i < I; i++) s += hid[i] * wd[((size_t)e * I + i) * H + hh];
                ref[(size_t)t * H + hh] += w * s;
            }
        }
    }
    std::vector<float> got((size_t)T * H);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)T * H * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 5e-3f + 5e-4f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s T=%d H=%d I=%d E=%d K=%d: %s", tag, T, H, I, E, K, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first], first == SIZE_MAX ? 0.f : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(83);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-1.0f, 1.0f);

    // statement example (hand-checked: SiLU(1)=0.7311)
    {
        std::vector<float> x = {1, 0, 0, 1};
        std::vector<int> ids = {0, 1};
        std::vector<float> ws = {1.0f, 0.5f};
        std::vector<float> I2 = {1, 0, 0, 1};
        std::vector<float> I2x2 = {2, 0, 0, 2};
        std::vector<float> wg = I2, wu = I2, wd = I2;         // expert 0
        wg.insert(wg.end(), I2.begin(), I2.end());            // expert 1 gate
        wu.insert(wu.end(), I2x2.begin(), I2x2.end());        // expert 1 up = 2I
        wd.insert(wd.end(), I2.begin(), I2.end());            // expert 1 down
        int* d_x = (int*)cuda_malloc_f(4); int* d_ids = cuda_malloc_i(2);
        int* d_ws = (int*)cuda_malloc_f(2); int* d_wg = (int*)cuda_malloc_f(8);
        int* d_wu = (int*)cuda_malloc_f(8); int* d_wd = (int*)cuda_malloc_f(8);
        int* d_out = (int*)cuda_malloc_f(4);
        std::vector<float> g4(4, 777.0f);
        cuda_memcpy_h2d(d_out, g4.data(), 16);
        cuda_memcpy_h2d(d_x, x.data(), 16); cuda_memcpy_h2d(d_ids, ids.data(), 8);
        cuda_memcpy_h2d(d_ws, ws.data(), 8);
        cuda_memcpy_h2d(d_wg, wg.data(), 32); cuda_memcpy_h2d(d_wu, wu.data(), 32);
        cuda_memcpy_h2d(d_wd, wd.data(), 32);
        solve((float*)d_x, (int*)d_ids, (float*)d_ws, (float*)d_wg, (float*)d_wu, (float*)d_wd,
              (float*)d_out, 2, 2, 2, 2, 1);
        cuda_sync();
        std::vector<float> want = {0.7311f, 0.0f, 0.0f, 0.7311f}, got(4);
        cuda_memcpy_d2h(got.data(), d_out, 16);
        bool ok = true;
        for (int i = 0; i < 4; i++)
            if (fabsf(got[i] - want[i]) > 2e-3f) { printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false; }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // K=2 with distinct ids, small dims
    {
        int T = 6, H = 8, I = 12, E = 4, K = 2;
        std::vector<float> x((size_t)T * H), ws((size_t)T * K);
        std::vector<int> ids((size_t)T * K);
        for (auto& v : x) v = nd(rng);
        for (auto& v : ws) v = wd(rng);
        for (int t = 0; t < T; t++) {
            ids[(size_t)t * K] = t % E;
            ids[(size_t)t * K + 1] = (t + 1) % E;
        }
        std::vector<float> wg((size_t)E * H * I), wu((size_t)E * H * I), wdown((size_t)E * I * H);
        for (auto& v : wg) v = nd(rng);
        for (auto& v : wu) v = nd(rng);
        for (auto& v : wdown) v = nd(rng);
        if (!run_case(x, ids, ws, wg, wu, wdown, T, H, I, E, K, "k2-small")) return 1;
    }
    // an expert with no tokens
    {
        int T = 4, H = 6, I = 8, E = 4, K = 1;
        std::vector<float> x((size_t)T * H), ws((size_t)T * K);
        std::vector<int> ids((size_t)T * K);
        for (auto& v : x) v = nd(rng);
        for (auto& v : ws) v = wd(rng);
        for (int t = 0; t < T; t++) ids[t] = t % 3;   // expert 3 never used
        std::vector<float> wg((size_t)E * H * I), wu((size_t)E * H * I), wdown((size_t)E * I * H);
        for (auto& v : wg) v = nd(rng);
        for (auto& v : wu) v = nd(rng);
        for (auto& v : wdown) v = nd(rng);
        if (!run_case(x, ids, ws, wg, wu, wdown, T, H, I, E, K, "empty-expert")) return 1;
    }
    // negative weights, zero weights
    {
        int T = 5, H = 4, I = 6, E = 3, K = 2;
        std::vector<float> x((size_t)T * H), ws((size_t)T * K);
        std::vector<int> ids((size_t)T * K);
        for (auto& v : x) v = nd(rng);
        for (int t = 0; t < T; t++) { ws[(size_t)t * K] = -0.7f; ws[(size_t)t * K + 1] = 0.0f; }
        for (int t = 0; t < T; t++) { ids[(size_t)t * K] = t % E; ids[(size_t)t * K + 1] = (t + 2) % E; }
        std::vector<float> wg((size_t)E * H * I), wu((size_t)E * H * I), wdown((size_t)E * I * H);
        for (auto& v : wg) v = nd(rng);
        for (auto& v : wu) v = nd(rng);
        for (auto& v : wdown) v = nd(rng);
        if (!run_case(x, ids, ws, wg, wu, wdown, T, H, I, E, K, "neg-weights")) return 1;
    }
    // odd dims (tiles edge cases)
    {
        int T = 7, H = 17, I = 19, E = 5, K = 2;
        std::vector<float> x((size_t)T * H), ws((size_t)T * K);
        std::vector<int> ids((size_t)T * K);
        for (auto& v : x) v = nd(rng);
        for (auto& v : ws) v = wd(rng);
        for (int t = 0; t < T; t++) { ids[(size_t)t * K] = t % E; ids[(size_t)t * K + 1] = (t + 3) % E; }
        std::vector<float> wg((size_t)E * H * I), wu((size_t)E * H * I), wdown((size_t)E * I * H);
        for (auto& v : wg) v = nd(rng);
        for (auto& v : wu) v = nd(rng);
        for (auto& v : wdown) v = nd(rng);
        if (!run_case(x, ids, ws, wg, wu, wdown, T, H, I, E, K, "odd-dims")) return 1;
    }
    // perf shape
    {
        int T = 4096, H = 1024, I = 1408, E = 16, K = 2;
        std::vector<float> x((size_t)T * H), ws((size_t)T * K);
        std::vector<int> ids((size_t)T * K);
        for (auto& v : x) v = nd(rng);
        for (auto& v : ws) v = wd(rng);
        for (int t = 0; t < T; t++) { ids[(size_t)t * K] = t % E; ids[(size_t)t * K + 1] = (t + 7) % E; }
        std::vector<float> wg((size_t)E * H * I), wu((size_t)E * H * I), wdown((size_t)E * I * H);
        for (auto& v : wg) v = nd(rng);
        for (auto& v : wu) v = nd(rng);
        for (auto& v : wdown) v = nd(rng);
        if (!run_case(x, ids, ws, wg, wu, wdown, T, H, I, E, K, "perf-shape")) return 1;
    }
    printf("fused-moe-swiglu: all ok\n");
    return 0;
}
