// Spec: Connected Components (medium)
// LeetGPU challenge 79: label[v] = min vertex ID in v's component. Undirected edges,
// self-loops/dupes allowed. Exact equality on int labels.
// Perf: N=1,000,000, M=5,000,000.
// Signature: solve(src, dst, labels, N, M)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const int* src, const int* dst, int* labels, int N, int M);

// CPU reference: union-find with path compression
struct DSU {
    std::vector<int> p;
    int find(int x) { while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; } return x; }
    void uni(int a, int b) { a = find(a); b = find(b); if (a < b) p[b] = a; else if (b < a) p[a] = b; }
};

static bool run_case(const std::vector<int>& src, const std::vector<int>& dst, int N,
                     const char* tag) {
    int M = (int)src.size();
    int* d_src = cuda_malloc_i(M);
    int* d_dst = cuda_malloc_i(M);
    int* d_lab = cuda_malloc_i(N);
    cuda_memcpy_h2d(d_src, src.data(), M * 4);
    cuda_memcpy_h2d(d_dst, dst.data(), M * 4);

    solve(d_src, d_dst, (int*)d_lab, N, M);
    cuda_sync();

    DSU dsu; dsu.p.resize(N);
    for (int i = 0; i < N; i++) dsu.p[i] = i;
    for (int e = 0; e < M; e++) dsu.uni(src[e], dst[e]);
    std::vector<int> ref(N);
    for (int i = 0; i < N; i++) ref[i] = dsu.find(i);

    std::vector<int> got(N);
    cuda_memcpy_d2h(got.data(), d_lab, N * 4);
    int bad = 0, first = -1;
    for (int i = 0; i < N; i++)
        if (got[i] != ref[i]) { if (first < 0) first = i; bad++; }
    bool ok = bad == 0;
    printf("%-14s N=%d M=%d: %s", tag, N, M, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first v=%d got %d want %d)", bad, first, got[first], ref[first]);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(21);

    // statement example
    if (!run_case({0, 1, 3}, {1, 2, 4}, 5, "example")) return 1;
    // single vertex, self-loop
    if (!run_case({0}, {0}, 1, "self-loop")) return 1;
    // duplicates + self-loops mixed
    if (!run_case({2, 2, 0, 1, 1}, {2, 2, 1, 0, 1}, 4, "dupes")) return 1;
    // path graph (long chain — stress convergence depth)
    {
        int N = 1000;
        std::vector<int> src(N - 1), dst(N - 1);
        for (int i = 0; i + 1 < N; i++) { src[i] = i; dst[i] = i + 1; }
        if (!run_case(src, dst, N, "path-1000")) return 1;
    }
    // star graph centered at min vertex
    {
        int N = 500;
        std::vector<int> src(N - 1), dst(N - 1);
        for (int i = 1; i < N; i++) { src[i - 1] = 0; dst[i - 1] = i; }
        if (!run_case(src, dst, N, "star")) return 1;
    }
    // many components
    {
        int N = 1000;
        std::vector<int> src, dst;
        for (int c = 0; c < 100; c++)
            for (int i = 0; i < 4; i++) { src.push_back(c * 10 + i); dst.push_back(c * 10 + i + 1); }
        if (!run_case(src, dst, N, "100-components")) return 1;
    }
    // random graph, moderate
    {
        int N = 50000, M = 200000;
        std::vector<int> src(M), dst(M);
        std::uniform_int_distribution<int> v(0, N - 1);
        for (int e = 0; e < M; e++) { src[e] = v(rng); dst[e] = v(rng); }
        if (!run_case(src, dst, N, "random-50k")) return 1;
    }
    // perf shape
    {
        int N = 1000000, M = 5000000;
        std::vector<int> src(M), dst(M);
        std::uniform_int_distribution<int> v(0, N - 1);
        for (int e = 0; e < M; e++) { src[e] = v(rng); dst[e] = v(rng); }
        if (!run_case(src, dst, N, "perf-5M")) return 1;
    }
    printf("connected-components: all ok\n");
    return 0;
}
