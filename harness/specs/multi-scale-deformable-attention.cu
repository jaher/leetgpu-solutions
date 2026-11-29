// Spec: Multi-scale deformable attention (hard)
// LeetGPU challenge 123: bilinear sampling over a multi-scale pyramid.
// value (total_spatial, H, d); shapes (L, 2) int32; loc (Q, H, L, P, 2);
// aw (Q, H, L, P); out (Q, H, d). x = loc_x·W−0.5 (half-pixel), zero padding
// outside the level grid, weights used as given.
// Reference: CPU double. Tolerance 1e-4 + 1e-4 rel (platform atol/rtol).
// Perf: Q=21760, H=8, d=32, L=4, P=4, shapes [(128,128),(64,64),(32,32),(16,16)].
// Signature: solve(value, shapes, loc, aw, output, Q, H, d, L, P)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <tuple>

extern "C" void solve(const float* value, const int* spatial_shapes, const float* sampling_loc,
                      const float* attn_weight, float* output, int num_queries, int num_heads,
                      int head_dim, int num_levels, int num_points);

static bool run_case(const std::vector<float>& value, const std::vector<int>& shapes,
                     const std::vector<float>& loc, const std::vector<float>& aw,
                     int Q, int H, int d, int L, int P, bool full, const char* tag) {
    size_t vn = 0;
    std::vector<int> start(L, 0);
    {
        int acc = 0;
        for (int l = 0; l < L; l++) {
            start[l] = acc;
            acc += shapes[2 * l] * shapes[2 * l + 1];
        }
        vn = (size_t)acc * H * d;
    }
    size_t ln = (size_t)Q * H * L * P * 2, an = (size_t)Q * H * L * P;
    size_t on = (size_t)Q * H * d;
    int* d_v = (int*)cuda_malloc_f(vn);
    int* d_s = cuda_malloc_i(shapes.size());
    int* d_l = (int*)cuda_malloc_f(ln);
    int* d_a = (int*)cuda_malloc_f(an);
    int* d_o = (int*)cuda_malloc_f(on);
    std::vector<float> g(on, 777.0f);
    cuda_memcpy_h2d(d_o, g.data(), on * 4);
    cuda_memcpy_h2d(d_v, value.data(), vn * 4);
    cuda_memcpy_h2d(d_s, shapes.data(), shapes.size() * 4);
    cuda_memcpy_h2d(d_l, loc.data(), ln * 4);
    cuda_memcpy_h2d(d_a, aw.data(), an * 4);
    solve((float*)d_v, (int*)d_s, (float*)d_l, (float*)d_a, (float*)d_o, Q, H, d, L, P);
    cuda_sync();
    // double reference
    std::vector<float> got(on);
    cuda_memcpy_d2h(got.data(), d_o, on * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    std::vector<int> qs;
    if (full || Q <= 300) { for (int q = 0; q < Q; q++) qs.push_back(q); }
    else { for (int k = 0; k < 300; k++) qs.push_back((int)((long long)k * Q / 300)); }
    for (int q : qs) {
        for (int h = 0; h < H; h++) {
            std::vector<double> ref(d, 0.0);
            for (int l = 0; l < L; l++) {
                int hl = shapes[2 * l], wl = shapes[2 * l + 1];
                for (int p = 0; p < P; p++) {
                    double lx = loc[(((size_t)q * H + h) * L + l) * P * 2 + p * 2 + 0];
                    double ly = loc[(((size_t)q * H + h) * L + l) * P * 2 + p * 2 + 1];
                    double x = lx * wl - 0.5, y = ly * hl - 0.5;
                    double xf = floor(x), yf = floor(y);
                    double dx = x - xf, dy = y - yf;
                    int x0 = (int)xf, y0 = (int)yf;
                    double wgt = aw[((size_t)q * H + h) * L * P + l * P + p];
                    for (int i = 0; i < 2; i++)
                        for (int j = 0; j < 2; j++) {
                            int rr = y0 + i, cc = x0 + j;
                            if (rr < 0 || rr >= hl || cc < 0 || cc >= wl) continue;
                            double wcr = (i ? dy : 1 - dy) * (j ? dx : 1 - dx);
                            size_t voff = ((size_t)(start[l] + (size_t)rr * wl + cc) * H + h) * d;
                            for (int c = 0; c < d; c++)
                                ref[c] += wgt * wcr * (double)value[voff + c];
                        }
                }
            }
            for (int c = 0; c < d; c++) {
                size_t idx = ((size_t)q * H + h) * d + c;
                float df = fabsf(got[idx] - (float)ref[c]);
                if (df > 1e-4f + 1e-4f * (float)fabs(ref[c])) {
                    if (first == SIZE_MAX) first = idx;
                    bad++; if (df > worst) worst = df;
                }
            }
        }
    }
    bool ok = bad == 0;
    printf("%-12s Q=%d H=%d d=%d L=%d P=%d (%zu q): %s", tag, Q, H, d, L, P, qs.size(),
           ok ? "ok" : "FAIL");
    if (!ok) {
        size_t fi = (first == SIZE_MAX) ? 0 : first;
        printf(" (bad=%d first=[q%zu,h%zu,c%zu] got %g worst %g)", bad, fi / (H * d),
               (fi / d) % H, fi % d, first == SIZE_MAX ? 0.f : got[fi], worst);
    }
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    auto gen = [&](int Q, int H, int d, const std::vector<std::pair<int,int>>& shapes,
                   int P, float lo, float hi, bool zero_value, bool softmax_w) {
        int L = (int)shapes.size();
        int total = 0;
        for (auto& [hh, ww] : shapes) total += hh * ww;
        std::vector<float> value((size_t)total * H * d);
        if (!zero_value) for (auto& x : value) x = nd(rng);
        std::vector<int> sh;
        for (auto& [hh, ww] : shapes) { sh.push_back(hh); sh.push_back(ww); }
        std::vector<float> loc((size_t)Q * H * L * P * 2), aw((size_t)Q * H * L * P);
        for (auto& x : loc) x = lo + (hi - lo) * u01(rng);
        for (auto& x : aw) x = nd(rng);
        if (softmax_w) {
            // softmax over L·P per (q, h)
            for (int q = 0; q < Q; q++)
                for (int h = 0; h < H; h++) {
                    double mx = -1e300, sum = 0;
                    for (int i = 0; i < L * P; i++) {
                        double v = aw[((size_t)q * H + h) * L * P + i];
                        if (v > mx) mx = v;
                    }
                    for (int i = 0; i < L * P; i++) {
                        double v = aw[((size_t)q * H + h) * L * P + i];
                        double e = exp(v - mx);
                        aw[((size_t)q * H + h) * L * P + i] = (float)e;
                        sum += e;
                    }
                    for (int i = 0; i < L * P; i++)
                        aw[((size_t)q * H + h) * L * P + i] = (float)(aw[((size_t)q * H + h) * L * P + i] / sum);
                }
        }
        return std::make_tuple(value, sh, loc, aw);
    };
    // statement example (hand-checked [6.25, 3.25])
    {
        std::vector<float> value = {1, 2, 3, 4, 10};
        std::vector<int> shapes = {2, 2, 1, 1};
        std::vector<float> loc = {0.5f,0.5f, 0.5f,0.5f,   1.0f,1.0f, 0.5f,0.5f};
        std::vector<float> aw = {0.5f, 0.5f,  0.75f, 0.25f};
        if (!run_case(value, shapes, loc, aw, 2, 1, 1, 2, 1, true, "example")) return 1;
    }
    // 1x1 level, single point
    {
        auto [v, sh, l, a] = gen(1, 1, 1, {{1,1}}, 1, 0.0f, 1.0f, false, true);
        if (!run_case(v, sh, l, a, 1, 1, 1, 1, 1, true, "min")) return 1;
    }
    // non-square level
    {
        auto [v, sh, l, a] = gen(2, 1, 2, {{2,3}}, 2, 0.0f, 1.0f, false, true);
        if (!run_case(v, sh, l, a, 2, 1, 2, 1, 2, true, "non-square")) return 1;
    }
    // two levels
    {
        auto [v, sh, l, a] = gen(3, 2, 4, {{2,2},{1,1}}, 1, 0.0f, 1.0f, false, true);
        if (!run_case(v, sh, l, a, 3, 2, 4, 2, 1, true, "two-lev")) return 1;
    }
    // zero value → zero output
    {
        auto [v, sh, l, a] = gen(4, 2, 8, {{4,4},{2,2}}, 2, 0.0f, 1.0f, true, true);
        if (!run_case(v, sh, l, a, 4, 2, 8, 2, 2, true, "zero-v")) return 1;
    }
    // out-of-range locations [-0.1, 1.1], unnormalized weights
    {
        auto [v, sh, l, a] = gen(128, 4, 32, {{16,16},{8,8}}, 4, -0.1f, 1.1f, false, false);
        if (!run_case(v, sh, l, a, 128, 4, 32, 2, 4, true, "oob")) return 1;
    }
    // three levels pow2
    {
        auto [v, sh, l, a] = gen(256, 8, 32, {{32,32},{16,16},{8,8}}, 4, 0.0f, 1.0f, false, true);
        if (!run_case(v, sh, l, a, 256, 8, 32, 3, 4, false, "three-lev")) return 1;
    }
    // 8 points, d=64
    {
        auto [v, sh, l, a] = gen(1024, 4, 64, {{16,16},{8,8}}, 8, 0.0f, 1.0f, false, true);
        if (!run_case(v, sh, l, a, 1024, 4, 64, 2, 8, false, "8pts")) return 1;
    }
    // odd dims: 15x7 level, loc [-0.2, 1.2]
    {
        auto [v, sh, l, a] = gen(100, 3, 30, {{15,7},{5,3}}, 3, -0.2f, 1.2f, false, false);
        if (!run_case(v, sh, l, a, 100, 3, 30, 2, 3, true, "odd")) return 1;
    }
    // ragged small levels, 5 points
    {
        auto [v, sh, l, a] = gen(255, 5, 17, {{13,11},{7,5},{3,3},{2,1}}, 5, 0.0f, 1.0f, false, true);
        if (!run_case(v, sh, l, a, 255, 5, 17, 4, 5, true, "ragged")) return 1;
    }
    // perf shape: encoder self-attention over the whole pyramid
    {
        auto [v, sh, l, a] = gen(21760, 8, 32, {{128,128},{64,64},{32,32},{16,16}}, 4,
                                 0.0f, 1.0f, false, true);
        if (!run_case(v, sh, l, a, 21760, 8, 32, 4, 4, false, "perf-shape")) return 1;
    }
    printf("multi-scale-deformable-attention: all ok\n");
    return 0;
}
