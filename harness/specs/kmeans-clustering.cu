// Spec: K-means clustering (hard)
// LeetGPU challenge 20: Lloyd's algorithm on 2D points. Reference: CPU
// implementation with the same semantics (squared-distance argmin, ties to
// lowest index, mean update in fp64, empty cluster keeps previous centroid,
// early stop when no label changed). Tolerance: labels must match EXACTLY
// (integer); centroids within 1e-2 + 1e-2 rel (fp32 arithmetic order
// differences; statement tolerance class).
// Perf: k=5, max_iter=30, sample_size=10000.
// Signature: solve(data_x, data_y, init_cx, init_cy, labels, final_cx, final_cy,
//                  sample_size, k, max_iterations)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* data_x, const float* data_y,
                      const float* initial_centroid_x, const float* initial_centroid_y,
                      int* labels, float* final_centroid_x, float* final_centroid_y,
                      int sample_size, int k, int max_iterations);

struct KMResult {
    std::vector<int> labels;
    std::vector<float> cx, cy;
};

static KMResult cpu_kmeans(const std::vector<float>& dx, const std::vector<float>& dy,
                           std::vector<float> cx, std::vector<float> cy,
                           int n, int k, int max_it) {
    KMResult r;
    r.labels.assign(n, 0);
    for (int it = 0; it < max_it; it++) {
        bool changed = false;
        for (int i = 0; i < n; i++) {
            int best = 0;
            float bd = (dx[i]-cx[0])*(dx[i]-cx[0]) + (dy[i]-cy[0])*(dy[i]-cy[0]);
            for (int c = 1; c < k; c++) {
                float d = (dx[i]-cx[c])*(dx[i]-cx[c]) + (dy[i]-cy[c])*(dy[i]-cy[c]);
                if (d < bd) { bd = d; best = c; }
            }
            if (r.labels[i] != best) { r.labels[i] = best; changed = true; }
        }
        // update happens even on the no-change iteration (final centroids are
        // the means of the final labels — the kernel's order), then stop
        std::vector<double> sx(k, 0), sy(k, 0);
        std::vector<int> cnt(k, 0);
        for (int i = 0; i < n; i++) {
            sx[r.labels[i]] += dx[i];
            sy[r.labels[i]] += dy[i];
            cnt[r.labels[i]]++;
        }
        for (int c = 0; c < k; c++)
            if (cnt[c] > 0) { cx[c] = (float)(sx[c]/cnt[c]); cy[c] = (float)(sy[c]/cnt[c]); }
        if (!changed) break;
    }
    r.cx = cx;
    r.cy = cy;
    return r;
}

static bool run_case(const std::vector<float>& dx, const std::vector<float>& dy,
                     const std::vector<float>& icx, const std::vector<float>& icy,
                     int n, int k, int max_it, const char* tag) {
    int* d_x = (int*)cuda_malloc_f(n);
    int* d_y = (int*)cuda_malloc_f(n);
    int* d_icx = (int*)cuda_malloc_f(k);
    int* d_icy = (int*)cuda_malloc_f(k);
    int* d_l = cuda_malloc_i(n);
    int* d_fcx = (int*)cuda_malloc_f(k);
    int* d_fcy = (int*)cuda_malloc_f(k);
    cuda_memcpy_h2d(d_x, dx.data(), (size_t)n * 4);
    cuda_memcpy_h2d(d_y, dy.data(), (size_t)n * 4);
    cuda_memcpy_h2d(d_icx, icx.data(), k * 4);
    cuda_memcpy_h2d(d_icy, icy.data(), k * 4);
    std::vector<int> g(n, -777);
    cuda_memcpy_h2d(d_l, g.data(), (size_t)n * 4);
    solve((float*)d_x, (float*)d_y, (float*)d_icx, (float*)d_icy,
          (int*)d_l, (float*)d_fcx, (float*)d_fcy, n, k, max_it);
    cuda_sync();
    KMResult ref = cpu_kmeans(dx, dy, icx, icy, n, k, max_it);
    std::vector<int> got_l(n);
    std::vector<float> got_cx(k), got_cy(k);
    cuda_memcpy_d2h(got_l.data(), d_l, (size_t)n * 4);
    cuda_memcpy_d2h(got_cx.data(), d_fcx, k * 4);
    cuda_memcpy_d2h(got_cy.data(), d_fcy, k * 4);
    int badl = 0; size_t firstl = SIZE_MAX;
    for (int i = 0; i < n; i++)
        if (got_l[i] != ref.labels[i]) { if (firstl == SIZE_MAX) firstl = i; badl++; }
    int badc = 0; size_t firstc = SIZE_MAX; float worst = 0.0f;
    for (int c = 0; c < k; c++) {
        float df = fmaxf(fabsf(got_cx[c] - ref.cx[c]), fabsf(got_cy[c] - ref.cy[c]));
        float mag = fmaxf(fabsf(ref.cx[c]), fabsf(ref.cy[c]));
        if (df > 1e-2f + 1e-2f * mag) { if (firstc == SIZE_MAX) firstc = c; badc++; if (df > worst) worst = df; }
    }
    bool ok = badl == 0 && badc == 0;
    printf("%-14s n=%d k=%d it=%d: %s", tag, n, k, max_it, ok ? "ok" : "FAIL");
    if (!ok) {
        if (badl) printf(" (labels bad=%d first=[%zu] got %d want %d)", badl, firstl,
                         got_l[firstl], ref.labels[firstl]);
        if (badc) printf(" (centroids bad=%d first c%zu worst %g)", badc, firstc, worst);
    }
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(20);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // statement example: two obvious clusters
    {
        std::vector<float> dx = {1, 2, 8, 9}, dy = {1, 2, 8, 9};
        std::vector<float> icx = {1, 8}, icy = {1, 8};
        if (!run_case(dx, dy, icx, icy, 4, 2, 10, "example")) return 1;
    }
    // k = n: every point its own centroid
    {
        int n = 8;
        std::vector<float> dx(n), dy(n), icx(n), icy(n);
        for (int i = 0; i < n; i++) { dx[i] = dy[i] = (float)i; icx[i] = icy[i] = (float)i; }
        if (!run_case(dx, dy, icx, icy, n, n, 5, "k-eq-n")) return 1;
    }
    // k = 1: centroid = mean of all points
    {
        int n = 100;
        std::vector<float> dx(n), dy(n);
        for (int i = 0; i < n; i++) { dx[i] = nd(rng); dy[i] = nd(rng); }
        std::vector<float> icx = {0.0f}, icy = {0.0f};
        if (!run_case(dx, dy, icx, icy, n, 1, 3, "k1")) return 1;
    }
    // duplicate points (exact ties in distance)
    {
        int n = 32;
        std::vector<float> dx(n), dy(n), icx = {0.0f, 1.0f}, icy = {0.0f, 1.0f};
        for (int i = 0; i < n; i++) {
            dx[i] = (float)(i % 2);   // half at (0,0), half at (1,1)
            dy[i] = dx[i];
        }
        if (!run_case(dx, dy, icx, icy, n, 2, 10, "dups")) return 1;
    }
    // empty-cluster case: a centroid initialized far from all data
    {
        int n = 64;
        std::vector<float> dx(n), dy(n);
        for (int i = 0; i < n; i++) { dx[i] = nd(rng) * 0.1f; dy[i] = nd(rng) * 0.1f; }
        std::vector<float> icx = {0.0f, 100.0f}, icy = {0.0f, 100.0f};
        if (!run_case(dx, dy, icx, icy, n, 2, 10, "far-centroid")) return 1;
    }
    // max_iterations = 0 edge? statement says 1..; skip. Single iteration:
    {
        int n = 256;
        std::vector<float> dx(n), dy(n);
        for (int i = 0; i < n; i++) { dx[i] = nd(rng); dy[i] = nd(rng); }
        std::vector<float> icx = {-2.0f, 2.0f}, icy = {-2.0f, 2.0f};
        if (!run_case(dx, dy, icx, icy, n, 2, 1, "one-iter")) return 1;
    }
    // random 3 clusters, k=5 (one centroid should go empty or merge)
    {
        int n = 512;
        std::vector<float> dx(n), dy(n);
        for (int i = 0; i < n; i++) {
            int cl = i % 3;
            dx[i] = nd(rng) + (float)(cl * 20);
            dy[i] = nd(rng) + (float)(cl * 20);
        }
        std::vector<float> icx = {0, 5, 10, 15, 20}, icy = {0, 5, 10, 15, 20};
        if (!run_case(dx, dy, icx, icy, n, 5, 30, "3clus-k5")) return 1;
    }
    // moderate: 20k points, k=8
    {
        int n = 20000, k = 8;
        std::vector<float> dx(n), dy(n);
        for (int i = 0; i < n; i++) { dx[i] = nd(rng) * 5.0f; dy[i] = nd(rng) * 5.0f; }
        std::vector<float> icx(k, 0.0f), icy(k, 0.0f);
        for (int c = 0; c < 8; c++) { icx[c] = (float)(c - 4) * 3.0f; icy[c] = (float)(c % 3) * 2.0f; }
        if (!run_case(dx, dy, icx, icy, n, 8, 30, "moderate")) return 1;
    }
    // perf shape: 10k points, k=5, 30 iters (CPU reference ok: 10k*5*30 = 1.5M)
    {
        int n = 10000;
        std::vector<float> dx(n), dy(n);
        for (int i = 0; i < n; i++) {
            int cl = i % 5;
            dx[i] = nd(rng) + (float)(cl * 10);
            dy[i] = nd(rng) + (float)(cl * 10);
        }
        std::vector<float> icx = {-5, 0, 5, 10, 15}, icy = {-5, 0, 5, 10, 15};
        if (!run_case(dx, dy, icx, icy, n, 5, 30, "perf-shape")) return 1;
    }
    printf("kmeans-clustering: all ok\n");
    return 0;
}
