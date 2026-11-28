// Spec: Paged KV-Cache Attention (medium)
// LeetGPU challenge 86: decode attention over paged KV cache.
// tol 1e-4. Perf: batch=8, 32 heads, D=128, block=16, ctx=2048.
// Signature: solve(const float* Q, const float* K_cache, const float* V_cache,
//                  const int* block_table, const int* context_lens, float* output,
//                  int batch_size, int num_heads, int head_dim, int block_size,
//                  int max_blocks_per_seq)
#include "../spec.h"
#include <cstdio>
#include <algorithm>
#include <random>
#include <string>

extern "C" void solve(const float* Q, const float* K_cache, const float* V_cache,
                      const int* block_table, const int* context_lens, float* output,
                      int batch_size, int num_heads, int head_dim, int block_size,
                      int max_blocks_per_seq);

static bool run_case(int batch, int heads, int D, int bs, int ctx, unsigned seed) {
    int max_blocks = (ctx + bs - 1) / bs;
    // physical pool: enough blocks for all sequences (identity-ish mapping
    // with shuffling to exercise the table)
    int pool_blocks = batch * max_blocks + 2;
    size_t nq = (size_t)batch * heads * D;
    size_t nkv = (size_t)pool_blocks * bs * heads * D;

    float* Q = cuda_malloc_f(nq);
    float* K = cuda_malloc_f(nkv);
    float* V = cuda_malloc_f(nkv);
    int* T = (int*)cuda_malloc_i((size_t)batch * max_blocks);
    int* L = (int*)cuda_malloc_i(batch);
    float* O = cuda_malloc_f(nq);

    fill_random_f(Q, nq, -2.0f, 2.0f, seed);
    fill_random_f(K, nkv, -2.0f, 2.0f, seed + 1);
    fill_random_f(V, nkv, -2.0f, 2.0f, seed + 2);

    // block table: distinct physical blocks per sequence (permuted)
    std::vector<int> perm(pool_blocks);
    for (int i = 0; i < pool_blocks; i++) perm[i] = i;
    std::mt19937 rng(seed + 99);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int> ht((size_t)batch * max_blocks);
    for (int b = 0; b < batch; b++)
        for (int j = 0; j < max_blocks; j++) ht[(size_t)b * max_blocks + j] = perm[b * max_blocks + j];
    upload_i(T, ht);

    std::vector<int> hl(batch);
    for (int b = 0; b < batch; b++) hl[b] = ctx;  // full contexts for simplicity
    upload_i(L, hl);

    solve(Q, K, V, T, L, O, batch, heads, D, bs, max_blocks);
    cuda_sync();

    // CPU reference
    std::vector<float> hq, hk, hv, href(nq, 0.0f);
    download_f(Q, nq, hq);
    download_f(K, nkv, hk);
    download_f(V, nkv, hv);
    double scale = 1.0 / sqrt((double)D);
    for (int b = 0; b < batch; b++)
        for (int h = 0; h < heads; h++) {
            std::vector<double> s(ctx);
            double mx = -1e300;
            for (int n = 0; n < ctx; n++) {
                int phys = ht[(size_t)b * max_blocks + n / bs];
                int t = n % bs;
                size_t base = ((size_t)phys * bs + t) * heads * D + (size_t)h * D;
                double acc = 0.0;
                for (int i = 0; i < D; i++)
                    acc += (double)hq[((size_t)b * heads + h) * D + i] * hk[base + i];
                s[n] = acc * scale;
                if (s[n] > mx) mx = s[n];
            }
            double sum = 0.0;
            for (int n = 0; n < ctx; n++) {
                s[n] = exp(s[n] - mx);
                sum += s[n];
            }
            for (int i = 0; i < D; i++) {
                double acc = 0.0;
                for (int n = 0; n < ctx; n++) {
                    int phys = ht[(size_t)b * max_blocks + n / bs];
                    int t = n % bs;
                    size_t base = ((size_t)phys * bs + t) * heads * D + (size_t)h * D;
                    acc += s[n] / sum * hv[base + i];
                }
                href[((size_t)b * heads + h) * D + i] = (float)acc;
            }
        }

    std::string detail;
    bool ok = compare_f(O, href.data(), nq, 1e-3f, 1e-3f, detail);
    if (!ok)
        fprintf(stderr, "paged-attn b=%d h=%d D=%d bs=%d ctx=%d: %s\n", batch, heads, D, bs, ctx,
                detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(1, 1, 4, 2, 2, 1)) return 1;      // upstream example shape
    if (!run_case(1, 2, 8, 4, 4, 2)) return 1;
    if (!run_case(3, 2, 8, 4, 6, 3)) return 1;      // ragged blocks (ctx=6, bs=4)
    if (!run_case(4, 4, 32, 16, 64, 4)) return 1;
    if (!run_case(4, 8, 64, 16, 128, 5)) return 1;
    if (!run_case(2, 4, 32, 16, 30, 6)) return 1;   // ctx not block-aligned
    if (!run_case(8, 32, 128, 16, 2048, 7)) return 1;  // perf shape
    return 0;
}
