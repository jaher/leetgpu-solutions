// Spec: Non-Maximum Suppression (hard)
// LeetGPU challenge 117: greedy IoU suppression, score desc / index asc order.
// keep NOT zero-initialized (prefill 777). Exact int comparison.
// Perf: N=16384.
// Signature: solve(boxes, scores, keep, N, iou_threshold)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>

extern "C" void solve(const float* boxes, const float* scores, int* keep, int N,
                      float iou_threshold);

static float iou_h(const float* a, const float* b) {
    float w = std::min(a[2], b[2]) - std::max(a[0], b[0]);
    float h = std::min(a[3], b[3]) - std::max(a[1], b[1]);
    if (w <= 0 || h <= 0) return 0;
    float inter = w * h;
    float aa = (a[2]-a[0])*(a[3]-a[1]), bb = (b[2]-b[0])*(b[3]-b[1]);
    return inter / (aa + bb - inter);
}

static bool run_case(const std::vector<float>& boxes, const std::vector<float>& scores,
                     int N, float thr, const char* tag) {
    int* d_b = (int*)cuda_malloc_f((size_t)N * 4);
    int* d_s = (int*)cuda_malloc_f(N);
    int* d_k = cuda_malloc_i(N);
    std::vector<int> g(N, 777);
    cuda_memcpy_h2d(d_k, g.data(), N * 4);
    cuda_memcpy_h2d(d_b, boxes.data(), (size_t)N * 4 * 4);
    cuda_memcpy_h2d(d_s, scores.data(), N * 4);
    solve((float*)d_b, (float*)d_s, (int*)d_k, N, thr);
    cuda_sync();
    std::vector<int> got(N);
    cuda_memcpy_d2h(got.data(), d_k, N * 4);
    // reference
    std::vector<int> order(N);
    for (int i = 0; i < N; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return scores[a] > scores[b];   // stable: equal scores keep index order
    });
    std::vector<int> ref(N, 0), supp(N, 0);
    for (int p = 0; p < N; p++) {
        int keeper = order[p];
        if (supp[keeper]) continue;
        ref[keeper] = 1;
        for (int q = p + 1; q < N; q++) {
            int cand = order[q];
            if (supp[cand]) continue;
            if (iou_h(&boxes[(size_t)keeper * 4], &boxes[(size_t)cand * 4]) > thr)
                supp[cand] = 1;
        }
    }
    int bad = 0, first = -1;
    for (int i = 0; i < N; i++)
        if (got[i] != ref[i]) { if (first < 0) first = i; bad++; }
    bool ok = bad == 0;
    printf("%-12s N=%d thr=%g: %s", tag, N, thr, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=%d got %d want %d)", bad, first, got[first], ref[first]);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(89);
    // statement example
    {
        std::vector<float> boxes = {0, 0, 40, 40,  5, 5, 45, 45,  60, 0, 100, 40,
                                    65, 5, 105, 45,  30, 50, 70, 90,  35, 55, 75, 95};
        std::vector<float> scores = {0.90f, 0.75f, 0.95f, 0.60f, 0.55f, 0.50f};
        std::vector<int> want = {1, 0, 1, 0, 1, 0};
        int* d_b = (int*)cuda_malloc_f(24); int* d_s = (int*)cuda_malloc_f(6);
        int* d_k = cuda_malloc_i(6);
        std::vector<int> g(6, 777);
        cuda_memcpy_h2d(d_k, g.data(), 24);
        cuda_memcpy_h2d(d_b, boxes.data(), 96);
        cuda_memcpy_h2d(d_s, scores.data(), 24);
        solve((float*)d_b, (float*)d_s, (int*)d_k, 6, 0.5f);
        cuda_sync();
        std::vector<int> got(6);
        cuda_memcpy_d2h(got.data(), d_k, 24);
        bool ok = true;
        for (int i = 0; i < 6; i++)
            if (got[i] != want[i]) { printf("example: [%d] got %d want %d\n", i, got[i], want[i]); ok = false; }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // single box
    {
        std::vector<float> b = {0, 0, 10, 10}, s = {0.5f};
        if (!run_case(b, s, 1, 0.5f, "single")) return 1;
    }
    // identical boxes (all suppressed but the first)
    {
        int N = 8;
        std::vector<float> b((size_t)N * 4), s(N);
        for (int i = 0; i < N; i++) { b[i*4]=0; b[i*4+1]=0; b[i*4+2]=10; b[i*4+3]=10; s[i] = 0.9f - i*0.01f; }
        if (!run_case(b, s, N, 0.5f, "identical")) return 1;
    }
    // equal scores (index-order tie)
    {
        int N = 6;
        std::vector<float> b = {0,0,10,10, 1,1,11,11, 50,50,60,60, 51,51,61,61, 100,100,110,110, 101,101,111,111};
        std::vector<float> s(N, 0.5f);
        if (!run_case(b, s, N, 0.5f, "equal-scores")) return 1;
    }
    // threshold 0 (suppresses everything with any overlap)
    {
        int N = 4;
        std::vector<float> b = {0,0,10,10, 5,5,15,15, 20,20,30,30, 21,21,31,31};
        std::vector<float> s = {0.9f, 0.8f, 0.7f, 0.6f};
        if (!run_case(b, s, N, 0.0f, "thr0")) return 1;
    }
    // threshold 1 (nothing suppresses: IoU < 1 strictly)
    {
        int N = 4;
        std::vector<float> b = {0,0,10,10, 0,0,10,10, 20,20,30,30, 20,20,30,30};
        std::vector<float> s = {0.9f, 0.8f, 0.7f, 0.6f};
        if (!run_case(b, s, N, 1.0f, "thr1")) return 1;
    }
    // random clusters (clusters of overlapping boxes)
    {
        int N = 2000;
        std::vector<float> b((size_t)N * 4), s(N);
        std::uniform_int_distribution<int> coord(-500, 500);
        std::uniform_real_distribution<float> sd(0.0f, 1.0f);
        for (int i = 0; i < N; i++) {
            int cx = coord(rng), cy = coord(rng), w = 20 + coord(rng) % 100, h = 20 + coord(rng) % 100;
            b[i*4] = (float)cx; b[i*4+1] = (float)cy; b[i*4+2] = (float)(cx + w); b[i*4+3] = (float)(cy + h);
            s[i] = sd(rng);
        }
        if (!run_case(b, s, N, 0.5f, "clusters")) return 1;
    }
    // non-pow2 N near padding boundary
    {
        int N = 5000;
        std::vector<float> b((size_t)N * 4), s(N);
        std::uniform_int_distribution<int> coord(-1000, 1000);
        std::uniform_real_distribution<float> sd(0.0f, 1.0f);
        for (int i = 0; i < N; i++) {
            int cx = coord(rng), cy = coord(rng), w = 50, h = 50;
            b[i*4] = (float)cx; b[i*4+1] = (float)cy; b[i*4+2] = (float)(cx + w); b[i*4+3] = (float)(cy + h);
            s[i] = sd(rng);
        }
        if (!run_case(b, s, N, 0.4f, "n5000")) return 1;
    }
    // perf shape
    {
        int N = 16384;
        std::vector<float> b((size_t)N * 4), s(N);
        std::uniform_int_distribution<int> coord(-1000, 1000);
        std::uniform_real_distribution<float> sd(0.0f, 1.0f);
        for (int i = 0; i < N; i++) {
            int cx = coord(rng), cy = coord(rng), w = 50, h = 50;
            b[i*4] = (float)cx; b[i*4+1] = (float)cy; b[i*4+2] = (float)(cx + w); b[i*4+3] = (float)(cy + h);
            s[i] = sd(rng);
        }
        if (!run_case(b, s, N, 0.5f, "perf-shape")) return 1;
    }
    printf("non-max-suppression: all ok\n");
    return 0;
}
