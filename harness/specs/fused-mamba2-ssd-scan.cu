// Spec: Fused Mamba-2 SSD scan (hard)
// LeetGPU challenge 154: per-(b,h) selective SSM scan with fused softplus, D-skip,
// silu gate. Tolerance 2e-3 relative (long dependent chain, fp32; 4096-step decay
// products stay in fp32 range: A*Delta <= 0 so decay <= 1 — no overflow).
// Perf: batch=2, seq=4096, heads=32, hd=64, groups=4, sdim=128.
// Signature: solve(x, dt, dt_bias, A, B, C, D, z, y, batch, seq_len, num_heads,
//                  head_dim, num_groups, state_dim)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* x, const float* dt, const float* dt_bias, const float* A,
                      const float* B, const float* C, const float* D, const float* z, float* y,
                      int batch, int seq_len, int num_heads, int head_dim, int num_groups,
                      int state_dim);

static bool run_case(const std::vector<float>& x, const std::vector<float>& dt,
                     const std::vector<float>& dtb, const std::vector<float>& A,
                     const std::vector<float>& B, const std::vector<float>& C,
                     const std::vector<float>& Dv, const std::vector<float>& z,
                     int batch, int seq_len, int H, int P, int G, int N,
                     const char* tag) {
    int* d_x = (int*)cuda_malloc_f((size_t)batch * seq_len * H * P);
    int* d_dt = (int*)cuda_malloc_f((size_t)batch * seq_len * H);
    int* d_dtb = (int*)cuda_malloc_f(H);
    int* d_A = (int*)cuda_malloc_f(H);
    int* d_B = (int*)cuda_malloc_f((size_t)batch * seq_len * G * N);
    int* d_C = (int*)cuda_malloc_f((size_t)batch * seq_len * G * N);
    int* d_D = (int*)cuda_malloc_f(H);
    int* d_z = (int*)cuda_malloc_f((size_t)batch * seq_len * H * P);
    int* d_y = (int*)cuda_malloc_f((size_t)batch * seq_len * H * P);
    std::vector<float> g((size_t)batch * seq_len * H * P, 777.0f);
    cuda_memcpy_h2d(d_y, g.data(), (size_t)batch * seq_len * H * P * 4);
    cuda_memcpy_h2d(d_x, x.data(), x.size() * 4);
    cuda_memcpy_h2d(d_dt, dt.data(), dt.size() * 4);
    cuda_memcpy_h2d(d_dtb, dtb.data(), dtb.size() * 4);
    cuda_memcpy_h2d(d_A, A.data(), A.size() * 4);
    cuda_memcpy_h2d(d_B, B.data(), B.size() * 4);
    cuda_memcpy_h2d(d_C, C.data(), C.size() * 4);
    cuda_memcpy_h2d(d_D, Dv.data(), Dv.size() * 4);
    cuda_memcpy_h2d(d_z, z.data(), z.size() * 4);
    solve((float*)d_x, (float*)d_dt, (float*)d_dtb, (float*)d_A, (float*)d_B, (float*)d_C,
          (float*)d_D, (float*)d_z, (float*)d_y, batch, seq_len, H, P, G, N);
    cuda_sync();
    // double reference
    std::vector<float> ref((size_t)batch * seq_len * H * P);
    for (int b = 0; b < batch; b++)
        for (int h = 0; h < H; h++) {
            int gq = h / (H / G);
            std::vector<double> S((size_t)P * N, 0.0);
            for (int t = 0; t < seq_len; t++) {
                double delta = log1p(exp((double)dt[((size_t)b * seq_len + t) * H + h] + dtb[h]));
                double decay = exp((double)A[h] * delta);
                for (int p = 0; p < P; p++)
                    for (int s = 0; s < N; s++)
                        S[(size_t)p * N + s] *= decay;
                for (int p = 0; p < P; p++) {
                    double xv = x[(((size_t)b * seq_len + t) * H + h) * P + p];
                    for (int s = 0; s < N; s++)
                        S[(size_t)p * N + s] += delta * xv *
                            B[(((size_t)b * seq_len + t) * G + gq) * N + s];
                }
                for (int p = 0; p < P; p++) {
                    double acc = 0;
                    for (int s = 0; s < N; s++)
                        acc += S[(size_t)p * N + s] *
                            C[(((size_t)b * seq_len + t) * G + gq) * N + s];
                    double xv = x[(((size_t)b * seq_len + t) * H + h) * P + p];
                    double zv = z[(((size_t)b * seq_len + t) * H + h) * P + p];
                    double silu = zv / (1.0 + exp(-zv));
                    ref[(((size_t)b * seq_len + t) * H + h) * P + p] =
                        (float)((acc + Dv[h] * xv) * silu);
                }
            }
        }
    std::vector<float> got((size_t)batch * seq_len * H * P);
    cuda_memcpy_d2h(got.data(), d_y, (size_t)batch * seq_len * H * P * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 2e-3f + 2e-3f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s b=%d seq=%d H=%d P=%d G=%d N=%d: %s", tag, batch, seq_len, H, P, G, N,
           ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first], first == SIZE_MAX ? 0.f : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(91);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> dtraw(-5.0f, 5.0f);

    // statement example (hand-checked values)
    {
        std::vector<float> x = {1, 2, 0, -1, 2, 0};
        std::vector<float> dt(3, 0.0f), dtb = {0.0f}, A = {-1.0f}, Dv = {0.5f};
        std::vector<float> B = {1, 0, 0, 1, 1, 1}, C = {1, 0, 1, 1, 0, 1};
        std::vector<float> z(6, 1.0f);
        std::vector<float> want = {0.8722605f, 1.7445210f, 0.2533656f, -0.3655293f,
                                   1.7445210f, -0.2533656f};
        int* d_x = (int*)cuda_malloc_f(6); int* d_dt = (int*)cuda_malloc_f(3);
        int* d_dtb = (int*)cuda_malloc_f(1); int* d_A = (int*)cuda_malloc_f(1);
        int* d_B = (int*)cuda_malloc_f(6); int* d_C = (int*)cuda_malloc_f(6);
        int* d_D = (int*)cuda_malloc_f(1); int* d_z = (int*)cuda_malloc_f(6);
        int* d_y = (int*)cuda_malloc_f(6);
        std::vector<float> g6(6, 777.0f);
        cuda_memcpy_h2d(d_y, g6.data(), 24);
        cuda_memcpy_h2d(d_x, x.data(), 24); cuda_memcpy_h2d(d_dt, dt.data(), 12);
        cuda_memcpy_h2d(d_dtb, dtb.data(), 4); cuda_memcpy_h2d(d_A, A.data(), 4);
        cuda_memcpy_h2d(d_B, B.data(), 24); cuda_memcpy_h2d(d_C, C.data(), 24);
        cuda_memcpy_h2d(d_D, Dv.data(), 4); cuda_memcpy_h2d(d_z, z.data(), 24);
        solve((float*)d_x, (float*)d_dt, (float*)d_dtb, (float*)d_A, (float*)d_B, (float*)d_C,
              (float*)d_D, (float*)d_z, (float*)d_y, 1, 3, 1, 2, 1, 2);
        cuda_sync();
        std::vector<float> got(6);
        cuda_memcpy_d2h(got.data(), d_y, 24);
        bool ok = true;
        for (int i = 0; i < 6; i++)
            if (fabsf(got[i] - want[i]) > 2e-3f) { printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false; }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // tiny random with multiple heads/groups
    {
        int b = 2, seq = 5, H = 4, P = 3, G = 2, N = 4;
        std::vector<float> x((size_t)b * seq * H * P), dt((size_t)b * seq * H), z((size_t)b * seq * H * P);
        std::vector<float> dtb(H), A(H), Dv(H), B((size_t)b * seq * G * N), C((size_t)b * seq * G * N);
        for (auto& v : x) v = nd(rng);
        for (auto& v : dt) v = dtraw(rng);
        for (auto& v : z) v = nd(rng);
        for (auto& v : dtb) v = dtraw(rng);
        for (auto& v : A) v = -0.1f - (float)(rng() % 100) / 100.0f * 15.9f;
        for (auto& v : Dv) v = nd(rng);
        for (auto& v : B) v = nd(rng);
        for (auto& v : C) v = nd(rng);
        if (!run_case(x, dt, dtb, A, B, C, Dv, z, b, seq, H, P, G, N, "tiny-multi")) return 1;
    }
    // extreme dt (+30 → huge Delta → decay ~ exp(-16*large) → 0; and softplus overflow)
    {
        int b = 1, seq = 4, H = 2, P = 2, G = 1, N = 2;
        std::vector<float> x((size_t)b * seq * H * P), dt((size_t)b * seq * H, 30.0f), z((size_t)b * seq * H * P);
        std::vector<float> dtb(H, 0.0f), A = {-16.0f, -0.01f}, Dv(H), B((size_t)b * seq * G * N), C((size_t)b * seq * G * N);
        for (auto& v : x) v = nd(rng);
        for (auto& v : z) v = nd(rng);
        for (auto& v : Dv) v = nd(rng);
        for (auto& v : B) v = nd(rng);
        for (auto& v : C) v = nd(rng);
        if (!run_case(x, dt, dtb, A, B, C, Dv, z, b, seq, H, P, G, N, "dt-extreme")) return 1;
    }
    // moderate: seq=256
    {
        int b = 2, seq = 256, H = 8, P = 16, G = 2, N = 32;
        std::vector<float> x((size_t)b * seq * H * P), dt((size_t)b * seq * H), z((size_t)b * seq * H * P);
        std::vector<float> dtb(H), A(H), Dv(H), B((size_t)b * seq * G * N), C((size_t)b * seq * G * N);
        for (auto& v : x) v = nd(rng);
        for (auto& v : dt) v = dtraw(rng);
        for (auto& v : z) v = nd(rng);
        for (auto& v : dtb) v = dtraw(rng);
        for (auto& v : A) v = -0.1f - (float)(rng() % 100) / 100.0f * 15.9f;
        for (auto& v : Dv) v = nd(rng);
        for (auto& v : B) v = nd(rng);
        for (auto& v : C) v = nd(rng);
        if (!run_case(x, dt, dtb, A, B, C, Dv, z, b, seq, H, P, G, N, "seq256")) return 1;
    }
    // perf shape
    {
        int b = 2, seq = 4096, H = 32, P = 64, G = 4, N = 128;
        std::vector<float> x((size_t)b * seq * H * P), dt((size_t)b * seq * H), z((size_t)b * seq * H * P);
        std::vector<float> dtb(H), A(H), Dv(H), B((size_t)b * seq * G * N), C((size_t)b * seq * G * N);
        for (auto& v : x) v = nd(rng);
        for (auto& v : dt) v = dtraw(rng);
        for (auto& v : z) v = nd(rng);
        for (auto& v : dtb) v = dtraw(rng);
        for (auto& v : A) v = -0.1f - (float)(rng() % 100) / 100.0f * 15.9f;
        for (auto& v : Dv) v = nd(rng);
        for (auto& v : B) v = nd(rng);
        for (auto& v : C) v = nd(rng);
        if (!run_case(x, dt, dtb, A, B, C, Dv, z, b, seq, H, P, G, N, "perf-shape")) return 1;
    }
    printf("fused-mamba2-ssd-scan: all ok\n");
    return 0;
}
