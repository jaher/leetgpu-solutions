// Spec: Nearest Neighbor (medium)
// LeetGPU challenge 38: indices[i] = argmin_{j≠i} |p_i - p_j|^2 for N 3D
// points (flat N*3). EXACT (atol=rtol=0, integer output). Ties → lowest j
// (torch.argmin). Perf: N=10000, coords [-1000,1000).
// Signature: solve(const float* points, int* indices, int N)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <string>

extern "C" void solve(const float* points, int* indices, int N);

static bool run_case(int N, unsigned seed) {
    size_t n3 = (size_t)N * 3;
    float* P = cuda_malloc_f(n3);
    int* I = (int*)cuda_malloc_i(N);
    fill_random_f(P, n3, -1000.0f, 1000.0f, seed);

    solve(P, I, N);
    cuda_sync();

    std::vector<float> h;
    download_f(P, n3, h);
    std::vector<int> href(N);
    for (int i = 0; i < N; i++) {
        float best = 1e30f;
        int bj = 0;
        for (int j = 0; j < N; j++) {
            if (j == i) continue;
            float dx = h[3 * i] - h[3 * j];
            float dy = h[3 * i + 1] - h[3 * j + 1];
            float dz = h[3 * i + 2] - h[3 * j + 2];
            float d = dx * dx + dy * dy + dz * dz;
            if (d < best) {
                best = d;
                bj = j;
            }
        }
        href[i] = bj;
    }

    std::string detail;
    bool ok = compare_i(I, href.data(), N, detail);
    if (!ok) fprintf(stderr, "nearest-neighbor N=%d: %s\n", N, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(2, 1)) return 1;       // only one candidate each
    if (!run_case(3, 2)) return 1;
    if (!run_case(10, 3)) return 1;
    if (!run_case(100, 4)) return 1;
    if (!run_case(1000, 5)) return 1;
    if (!run_case(10000, 6)) return 1;   // perf shape
    return 0;
}
