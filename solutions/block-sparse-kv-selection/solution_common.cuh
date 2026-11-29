// Block-sparse KV selection attention, decode step (LeetGPU #119, hard):
// per head, mean-pool K into block summaries, score each block with the
// UNSCALED dot Q·mean(K), keep the top min(num_selected, num_blocks) blocks
// (ties → smaller index), then single softmax attention over the selected
// positions with scale 1/√head_dim. Perf shape H=32, S=8192, d=128,
// block=64, sel=32 (128 blocks → 32 kept).
//
// Design — three small kernels:
//   1. bk_pool: one block per (head, summary block): block mean of K rows
//      (block_size ≤ 256 rows, d ≤ 128: 256 threads, block-uniform).
//   2. bk_select: one warp per (head, block chunk): score σ = Q·meanK
//      (unscaled), then a deterministic top-k selection — insertion of each
//      block into a sorted k-array held in registers/smem per head. H ≤ 64,
//      num_blocks ≤ 256, k ≤ 256: a simple O(num_blocks·k) insertion per
//      head on ONE warp (or one thread) is trivially fast at these sizes.
//   3. bk_attn: one warp per (head, selected block): flash-style online
//      softmax over the block's positions, then a per-head merge across
//      blocks... simpler: one BLOCK per head doing all selected positions
//      with a two-pass softmax (scores for ≤ sel·block ≤ 8192 positions —
//      pass 1 max, pass 2 sum+accumulate). 8192 positions × 128 d = the
//      dense worst case; at the perf shape 32·64 = 2048 positions.
// Kernel 3 as one block per head with 256 threads: scores computed by
// threads striding positions (each thread dots its positions), staged
// scores in smem, block max, block sum, block-weighted V accumulate.
#include <cuda_runtime.h>
#include <math_constants.h>

#define BK_THREADS 256

// 1. block-mean pooling: grid (num_blocks, H), 256 threads
__global__ void bk_pool(const float* __restrict__ K, float* __restrict__ means,
                        int S, int d, int bs, int nb) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int start = b * bs;
    const int cnt = min(bs, S - start);
    const int tid = threadIdx.x;
    extern __shared__ float sm[];
    for (int c = tid; c < d; c += BK_THREADS) {
        float acc = 0.f;
        for (int t = 0; t < cnt; t++)
            acc += K[((size_t)h * S + start + t) * d + c];
        sm[c] = acc / cnt;
    }
    __syncthreads();
    float* dst = means + ((size_t)h * nb + b) * d;
    for (int c = tid; c < d; c += BK_THREADS) dst[c] = sm[c];
}

// 2. deterministic top-k selection: one block per head. Threads cooperatively
// score all nb block summaries, then kmax rounds of block-argmax-with-masking
// (ties → the first, i.e. smaller, index wins: argmax reduction keeps the leftmost
// of equal maxima). Avoids the thread-per-head register-array insertion sort whose
// best[256]/bidx[256] spill to local memory (0.83 ms at the perf shape).
__global__ void __launch_bounds__(BK_THREADS)
bk_select(const float* __restrict__ Q, const float* __restrict__ means,
          int* __restrict__ sel_idx, int H, int d, int nb, int k) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int kmax = min(k, nb);
    const float* q = Q + (size_t)h * d;
    const float* mh = means + (size_t)h * nb * d;
    extern __shared__ float sm[];            // [scores nb][red 2*256]
    float* s_sc = sm;
    float* s_red = s_sc + nb;
    // cooperative scoring
    for (int b = tid; b < nb; b += BK_THREADS) {
        const float* mk = mh + (size_t)b * d;
        float acc = 0.f;
        for (int c = 0; c < d; c++) acc += q[c] * mk[c];
        s_sc[b] = acc;
    }
    __syncthreads();
    // kmax argmax rounds; ties resolve to the smaller block index
    for (int j = 0; j < kmax; j++) {
        float best = -CUDART_INF_F;
        int bbest = -1;
        for (int b = tid; b < nb; b += BK_THREADS) {
            if (s_sc[b] > best) { best = s_sc[b]; bbest = b; }
        }
        // block argmax reduce: (value, index) pairs, leftmost wins ties
        s_red[tid] = best;
        s_red[BK_THREADS + tid] = (float)bbest;
        __syncthreads();
        for (int off = BK_THREADS / 2; off > 0; off >>= 1) {
            if (tid < off) {
                float v2 = s_red[tid + off];
                int i2 = (int)s_red[BK_THREADS + tid + off];
                if (v2 > s_red[tid] || (v2 == s_red[tid] && i2 < (int)s_red[BK_THREADS + tid])) {
                    s_red[tid] = v2;
                    s_red[BK_THREADS + tid] = (float)i2;
                }
            }
            __syncthreads();
        }
        if (tid == 0) sel_idx[(size_t)h * kmax + j] = (int)s_red[BK_THREADS];
        int winner = (int)s_red[BK_THREADS];
        __syncthreads();
        if (tid == 0) s_sc[winner] = -CUDART_INF_F;
        __syncthreads();
    }
}

// 3. attention over selected positions: one block per head, two-pass softmax
__global__ void __launch_bounds__(BK_THREADS)
bk_attn(const float* __restrict__ Q, const float* __restrict__ K,
        const float* __restrict__ V, const int* __restrict__ sel_idx,
        float* __restrict__ out, int S, int d, int bs, int ksel) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int nb = (S + bs - 1) / bs;
    const int kmax = min(ksel, nb);
    const float* q = Q + (size_t)h * d;
    const int* sel = sel_idx + (size_t)h * kmax;
    const int npos = kmax * bs;                // upper bound of selected positions
    extern __shared__ float sm[];              // [scores npos][red 256]
    float* s_sc = sm;                          // scores per selected position
    float* s_red = s_sc + npos;                // reduction scratch
    // pass 1: score per selected position (positions packed in block order)
    for (int p = tid; p < npos; p += BK_THREADS) {
        int b = p / bs;
        if (b >= kmax) { s_sc[p] = -CUDART_INF_F; continue; }
        int start = sel[b] * bs;
        int cnt = min(bs, S - start);
        int t = p - b * bs;
        if (t >= cnt) { s_sc[p] = -CUDART_INF_F; continue; }
        const float* kr = K + ((size_t)h * S + start + t) * d;
        float acc = 0.f;
        for (int c = 0; c < d; c++) acc += q[c] * kr[c];
        s_sc[p] = acc * rsqrtf((float)d);
    }
    __syncthreads();
    // block max
    float mx = -CUDART_INF_F;
    for (int p = tid; p < npos; p += BK_THREADS) mx = fmaxf(mx, s_sc[p]);
    s_red[tid] = mx;
    __syncthreads();
    for (int off = BK_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
    }
    mx = s_red[0];
    // pass 2: weights + weighted V accumulate
    float* w = s_sc;                            // overwrite with exp weights
    float lsum = 0.f;
    for (int p = tid; p < npos; p += BK_THREADS) {
        float e = (s_sc[p] == -CUDART_INF_F) ? 0.f : __expf(s_sc[p] - mx);
        w[p] = e;
        lsum += e;
    }
    s_red[tid] = lsum;
    __syncthreads();
    for (int off = BK_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    float L = s_red[0];
    // weighted V accumulate: one output feature per thread group
    float* o = out + (size_t)h * d;
    for (int c = tid; c < d; c += BK_THREADS) {
        float acc = 0.f;
        for (int b = 0; b < kmax; b++) {
            int start = sel[b] * bs;
            int cnt = min(bs, S - start);
            for (int t = 0; t < cnt; t++) {
                int p = b * bs + t;
                acc += w[p] * V[((size_t)h * S + start + t) * d + c];
            }
        }
        o[c] = acc / L;
    }
}

// workspace cached across calls (cudaMalloc/free per call costs ~1ms — more than
// both kernels combined at the perf shape); grown geometrically when a call needs
// more than the current capacity.
static float* ws_means = nullptr;
static int* ws_sel = nullptr;
static size_t ws_means_cap = 0, ws_sel_cap = 0;

static void ensure_ws(size_t means_f, size_t sel_i) {
    if (means_f > ws_means_cap) {
        if (ws_means) cudaFree(ws_means);
        ws_means_cap = means_f + means_f / 2;
        cudaMalloc(&ws_means, ws_means_cap * 4);
    }
    if (sel_i > ws_sel_cap) {
        if (ws_sel) cudaFree(ws_sel);
        ws_sel_cap = sel_i + sel_i / 2;
        cudaMalloc(&ws_sel, ws_sel_cap * 4);
    }
}

// Q, K, V, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int num_heads,
                      int seq_len, int head_dim, int block_size, int num_selected) {
    int nb = (seq_len + block_size - 1) / block_size;
    int kmax = num_selected < nb ? num_selected : nb;
    ensure_ws((size_t)num_heads * nb * head_dim, (size_t)num_heads * kmax);
    float* d_means = ws_means; int* d_sel = ws_sel;
    bk_pool<<<dim3(nb, num_heads), BK_THREADS, head_dim * 4>>>(
        K, d_means, seq_len, head_dim, block_size, nb);
    size_t ssel = ((size_t)nb + 2 * BK_THREADS) * 4;
    bk_select<<<num_heads, BK_THREADS, ssel>>>(Q, d_means, d_sel, num_heads, head_dim, nb, kmax);
    size_t smem = ((size_t)2 * kmax * block_size + BK_THREADS) * 4;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(bk_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr_set = true;
    }
    bk_attn<<<num_heads, BK_THREADS, smem>>>(Q, K, V, d_sel, output, seq_len, head_dim,
                                             block_size, kmax);
    cudaDeviceSynchronize();
}
