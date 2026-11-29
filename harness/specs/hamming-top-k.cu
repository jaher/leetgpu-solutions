// Spec: Hamming Top-K Search (medium)
// LeetGPU challenge 122: N codes of W=8 int32 words; per-code Hamming distance
// to a W-word query; output the k codes with smallest distance, ties broken by
// ascending index (reference score = dist*N + index, topk smallest, sorted).
// Signature: solve(const int* codes, const int* query, int* output, int N, int k)
#include "../spec.h"
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>

extern "C" void solve(const int* codes, const int* query, int* output, int N, int k);

static const int W = 8;

static bool check(const std::vector<int>& codes, const std::vector<int>& query,
                  const int* out_d, int N, int k, const char* tag) {
    // reference
    std::vector<int> dist(N);
    for (int i = 0; i < N; i++) {
        int d = 0;
        for (int w = 0; w < W; w++) {
            unsigned x = (unsigned)codes[(size_t)i * W + w] ^ (unsigned)query[w];
            for (int b = 0; b < 32; b++) d += (x >> b) & 1;
        }
        dist[i] = d;
    }
    std::vector<int> idx(N);
    for (int i = 0; i < N; i++) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        if (dist[a] != dist[b]) return dist[a] < dist[b];
        return a < b;
    });
    std::vector<int> got(k);
    cuda_memcpy_d2h(got.data(), out_d, k * sizeof(int));
    int bad = 0;
    std::vector<int> cnt(N, 0);
    int oob = 0, dup = 0;
    for (int j = 0; j < k; j++) {
        if (got[j] < 0 || got[j] >= N) oob++;
        else { if (++cnt[got[j]] > 1) dup++; }
        if (got[j] != idx[j]) {
            bad++;
            if (bad <= 3)
                fprintf(stderr, "hamming-top-k %s N=%d k=%d: [%d] got %d want %d (dist %d vs %d)\n",
                        tag, N, k, j, got[j], idx[j], dist[idx[j]], dist[got[j]]);
        }
    }
    if (oob || dup)
        fprintf(stderr, "hamming-top-k %s: oob=%d dup=%d\n", tag, oob, dup);
    return bad == 0;
}

static bool run_case(const std::vector<int>& codes, const std::vector<int>& query, int k,
                     const char* tag) {
    int N = (int)codes.size() / W;
    int* dc = cuda_malloc_i(codes.size());
    int* dq = cuda_malloc_i(W);
    int* dout = cuda_malloc_i(k);
    upload_i(dc, codes);
    upload_i(dq, query);
    solve(dc, dq, dout, N, k);
    cuda_sync();
    bool ok = check(codes, query, dout, N, k, tag);
    cuda_free_all();
    return ok;
}

static bool run_random(int N, int k, unsigned seed, const char* tag) {
    std::vector<int> codes((size_t)N * W);
    std::vector<int> query(W);
    for (auto& v : codes) v = (int)(seed * 2654435761u + (size_t)&v);
    for (auto& v : query) v = (int)(seed * 40503u + 12345);
    return run_case(codes, query, k, tag);
}

extern "C" int run_spec() {
    // example: distances [2,1,3,2,1] -> k=2 -> indices [1,4]
    {
        std::vector<int> codes = {
            1, 2, 3, 0, 0, 0, 0, 0,
            0, 2, 3, 0, 0, 0, 0, 0,
            7, 0, 3, 0, 0, 0, 0, 0,
            1, 3, 2, 0, 0, 0, 0, 0,
            1, 2, 2, 0, 0, 0, 0, 0};
        std::vector<int> query = {1, 2, 3, 0, 0, 0, 0, 0};
        if (!run_case(codes, query, 2, "example")) return 1;
    }
    // tie at the cutoff (all-zero row wins, ties by index)
    {
        std::vector<int> codes = {
            1, 1, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
            -1, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 1, 1};
        std::vector<int> query(8, 0);
        if (!run_case(codes, query, 2, "tie-cutoff")) return 1;
    }
    if (!run_random(1, 1, 1, "k1")) return 1;
    if (!run_random(16, 16, 2, "k=N")) return 1;
    {
        // all identical codes: answer [0..k-1]
        std::vector<int> codes;
        for (int i = 0; i < 100; i++) {
            int row[8] = {5, -6, 7, -8, 9, -10, 11, -12};
            codes.insert(codes.end(), row, row + 8);
        }
        std::vector<int> query(8, 0);
        if (!run_case(codes, query, 37, "identical")) return 1;
    }
    {
        // bitwise NOT of query = distance 256 (last); query itself = 0 (first)
        std::vector<int> q = {123456789, -987654321, 0, -1, (int)0x80000000, 0x7fffffff, 1, -2};
        std::vector<int> nq;
        for (int v : q) nq.push_back(~v);
        std::vector<int> codes;
        auto push = [&](const std::vector<int>& row) { codes.insert(codes.end(), row.begin(), row.end()); };
        push(nq); push(q);
        std::vector<int> z(8, 0); push(z); push(nq); push(q);
        if (!run_case(codes, q, 5, "not-query")) return 1;
    }
    {
        // one bit per position across all 8 words (256 single-bit codes)
        std::vector<int> codes((size_t)256 * 8, 0);
        for (int b = 0; b < 256; b++)
            codes[(size_t)b * 8 + b / 32] = (b % 32 == 31) ? (int)0x80000000 : (1 << (b % 32));
        std::vector<int> query(8, 0);
        if (!run_case(codes, query, 20, "single-bits")) return 1;
    }
    {
        // tie straddling the cutoff (from upstream _from_distances)
        int qv[8] = {123456789, -987654321, 0, -1, (int)0x80000000, 0x7fffffff, 1, -2};
        std::vector<int> dists = {3, 1, 3, 0, 3, 2, 3, 3, 1, 3, 256, 130, 33, 32, 31};
        std::vector<int> codes;
        for (int d : dists) {
            unsigned mask = (d >= 32) ? 0xFFFFFFFFu : ((1u << d) - 1);
            for (int w = 0; w < W; w++) {
                unsigned x = (unsigned)qv[w] ^ mask;
                codes.push_back((int)x);
            }
        }
        std::vector<int> query(qv, qv + 8);
        if (!run_case(codes, query, 6, "tie-straddle")) return 1;
    }
#ifdef REALISTIC_ONLY
    return run_random(10000, 1024, 5, "realistic") ? 0 : 1;
#endif
    if (!run_random(256, 16, 3, "pow2")) return 1;
    if (!run_random(100, 10, 4, "non-pow2")) return 1;
    if (!run_random(10000, 1024, 5, "realistic")) return 1;
    return 0;
}
