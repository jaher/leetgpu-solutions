// Multi-Head Latent Attention decode step (LeetGPU #114, hard), weight-absorbed:
//   q̃_h = q_nope_h · W_UK_h                          (H × rank)
//   s_{h,t} = (q̃_h·c_t + q_pe_h·k_pe_t) / √(d+rope)   (H × S scores)
//   a_h = softmax(s_h);  latent_h = Σ_t a_{h,t}·c_t   (H × rank)
//   o_h = latent_h · W_UV_h                           (H × d)
// The cache (S × (rank+rope)) is never materialized into per-head keys — the
// absorption is the whole point. Perf shape H=128, S=4096, rank=512, d=128,
// rope=64: q̃ is 128×512 GEMM (tiny), scores 128×4096 dots of 576 (main work,
// 576 MFLOP·... = 2·128·4096·576 = 604 MFLOP), latent 128×4096×512 (537 MFLOP),
// o 128×512×128 (8.4 GFLOP — the BIG one).
//
// Design — 4 kernels (all streaming, no score matrix in HBM):
//   1. ml_qtilde: q̃ = q_nope·W_UK per head (block per head; rank ≤ 512,
//      d ≤ 128: 256 threads × d-fold dot per rank element → smem row).
//   2. ml_scores: block per (head, S-chunk of 32 rows): score = q̃·c + q_pe·k_pe,
//      online softmax (m, L) per warp with butterfly merge — partial (m, L,
//      acc[rank]) per S-chunk? The latent accumulator is rank-wide (512 floats
//      per row) — too big per thread. Split: scores+softmax weights first
//      (kernel 2 computes ONLY m, L partials per (head, chunk)), then kernel 3
//      recomputes weights e^{s−m} and accumulates latent = Σ w·c with a
//      thread-per-rank layout (rank ≤ 512 = 512 threads... 256 threads × 2).
//   3. ml_latent: block per (head, rank-chunk): latent[r] = Σ_t w_t·c_t[r].
//      Needs m, L (from kernel 2 via global) and the scores AGAIN — recompute
//      (cheap: one dot of 576 per position) or store weights in HBM (S×H
//      floats = 2 MB at perf shape — fine, store w in kernel 2 directly).
//   → kernel 2 stores w_{h,t} = e^{s−m_global}/L_global to HBM (needs global m,L
//      first). Split into: 2a) ml_maxL: per (head, chunk) partial m/L; 2b) tiny
//      reduce to global m, L per head; 2c) fold into kernel 3: recompute s per
//      position and w = e^{s−m}/L inline (no HBM weights at all).
//   4. ml_proj: o = latent·W_UV per head (block per head; the 8.4 GFLOP GEMM —
//      regblock shape (rank × d) per head: 512×128 output per head... grid
//      (head, rank-chunk) with 256 threads; each thread owns a few (r, c) pairs.
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void __launch_bounds__(256)
ml_qtilde2(const float* __restrict__ q, const float* __restrict__ W_UK,
           float* __restrict__ qt, int H, int d, int rope, int rank) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const float* qnope = q + (size_t)h * (d + rope);
    const float* wk = W_UK + ((size_t)h * d) * rank;      // (d, rank) per head
    for (int r = tid; r < rank; r += 256) {               // rank up to 512 > 256
        float acc = 0.f;
        for (int c = 0; c < d; c++) acc += qnope[c] * wk[(size_t)c * rank + r];
        qt[(size_t)h * rank + r] = acc;
    }
}

// 2. per-(head, chunk) max and sum-of-exp partials: block per (head, chunk),
// one warp per cache row (S-chunk of 8 rows, 256 threads)
__global__ void __launch_bounds__(256)
ml_maxL(const float* __restrict__ qt, const float* __restrict__ kv,
        const float* __restrict__ q, float* __restrict__ part_m,
        float* __restrict__ part_l, int H, int S, int rank, int d, int rope,
        float scale) {
    const int h = blockIdx.y;
    const int chunk = blockIdx.x;                 // 8 cache rows per block
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int t = chunk * 8 + warp;
    const int dr = rank + rope;
    if (t >= S) return;
    const float* qt_h = qt + (size_t)h * rank;
    const float* c = kv + (size_t)t * dr;
    const float* qpe = q + (size_t)h * (d + rope) + d;
    float a = 0.f;
    for (int r = lane; r < rank; r += 32) a += qt_h[r] * c[r];
    for (int r = lane; r < rope; r += 32) a += qpe[r] * kv[(size_t)t * dr + rank + r];
    a *= scale;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    // warp-level single score: m = s, L = 1 (one position per warp)
    if (lane == 0) {
        part_m[(size_t)h * S + t] = a;      // per-row partials — one warp per row
        part_l[(size_t)h * S + t] = 1.f;
    }
}

__global__ void ml_reduce2(const float* __restrict__ part_m, const float* __restrict__ part_l,
                           float* __restrict__ gm, float* __restrict__ gl,
                           int H, int nrows) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    // single thread per head: nrows ≤ 8192 serial merges of scalars — trivial
    if (tid != 0) return;
    float m = -CUDART_INF_F, l = 0.f;
    for (int c = 0; c < nrows; c++) {
        float m2 = part_m[(size_t)h * nrows + c];
        float l2 = part_l[(size_t)h * nrows + c];
        float mn = fmaxf(m, m2);
        float r1 = (m == -CUDART_INF_F) ? 0.f : __expf(m - mn);
        float r2 = (m2 == -CUDART_INF_F) ? 0.f : __expf(m2 - mn);
        l = l * r1 + l2 * r2;
        m = mn;
    }
    gm[h] = m;
    gl[h] = l;
}

// 4. latent = Σ_t w_t·c_t and o = latent·W_UV fused per head:
// block per head, 256 threads; pass A: latent[r] for r in [0, rank) —
// thread r recomputes w_t for ALL t (S dots of rank+rope each = too much!).
// Instead: two kernels — latent (thread per rank, loop t with w recomputed
// per t COOPERATIVELY? w_t needs a rank+rope dot = the score again.
// Recomputing the score per (thread, t) = rank× redundant. Store w in HBM:
// kernel 2c writes w (H×S floats, 2 MB at perf shape) — fine.
__global__ void __launch_bounds__(256)
ml_weights(const float* __restrict__ qt, const float* __restrict__ kv,
           const float* __restrict__ q, const float* __restrict__ gm,
           const float* __restrict__ gl, float* __restrict__ w,
           int H, int S, int rank, int d, int rope, float scale) {
    const int h = blockIdx.y;
    const int t0 = blockIdx.x * 256;
    const int tid = threadIdx.x;
    const int t = t0 + tid;
    if (t >= S) return;
    const int dr = rank + rope;
    const float* qt_h = qt + (size_t)h * rank;
    const float* c = kv + (size_t)t * dr;
    const float* qpe = q + (size_t)h * (d + rope) + d;
    float a = 0.f;
    for (int r = 0; r < rank; r++) a += qt_h[r] * c[r];
    for (int r = 0; r < rope; r++) a += qpe[r] * kv[(size_t)t * dr + rank + r];
    float m = gm[h], l = gl[h];
    w[(size_t)h * S + t] = __expf(a * scale - m) / l;
}

// 5. latent = Σ_t w_t·c_t: block per (head, rank-chunk of 256), thread per r
__global__ void __launch_bounds__(256)
ml_latent(const float* __restrict__ w, const float* __restrict__ kv,
          float* __restrict__ latent, int H, int S, int rank, int rope) {
    const int h = blockIdx.y;
    const int r = blockIdx.x * 256 + threadIdx.x;
    if (r >= rank) return;
    const int dr = rank + rope;
    const float* w_h = w + (size_t)h * S;
    float acc = 0.f;
    for (int t = 0; t < S; t++)
        acc += w_h[t] * kv[(size_t)t * dr + r];
    latent[(size_t)h * rank + r] = acc;
}

// 6. o = latent · W_UV_h : block per (head, d-chunk of 256), thread per c
__global__ void __launch_bounds__(256)
ml_proj(const float* __restrict__ latent, const float* __restrict__ W_UV,
        float* __restrict__ out, int H, int rank, int d) {
    const int h = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= d) return;
    const float* lat = latent + (size_t)h * rank;
    const float* wuv = W_UV + (size_t)h * rank * d;   // (rank, d) per head
    float acc = 0.f;
    for (int r = 0; r < rank; r++) acc += lat[r] * wuv[(size_t)r * d + c];
    out[(size_t)h * d + c] = acc;
}

// q, kv_cache, W_UK, W_UV, output are device pointers.
// CUDA-core fallback entry point (renamed from solve by round 21 so the GB10
// solution_sm121.cu can layer the tensor path on top and delegate the rest).
static void mla_cuda_core_solve(const float* q, const float* kv_cache, const float* W_UK, const float* W_UV,
                                float* output, int num_heads, int seq_len, int kv_lora_rank, int head_dim,
                                int rope_dim) {
    int H = num_heads, S = seq_len, rank = kv_lora_rank, d = head_dim, rope = rope_dim;
    float scale = rsqrtf((float)(d + rope));
    int nchunks = (S + 7) / 8;
    float *d_qt, *d_pm, *d_pl, *d_gm, *d_gl, *d_w, *d_lat;
    cudaMalloc(&d_qt, (size_t)H * rank * 4);
    cudaMalloc(&d_pm, (size_t)H * S * 4);
    cudaMalloc(&d_pl, (size_t)H * S * 4);
    cudaMalloc(&d_gm, (size_t)H * 4);
    cudaMalloc(&d_gl, (size_t)H * 4);
    cudaMalloc(&d_w, (size_t)H * S * 4);
    cudaMalloc(&d_lat, (size_t)H * rank * 4);
    ml_qtilde2<<<H, 256>>>(q, W_UK, d_qt, H, d, rope, rank);
    ml_maxL<<<dim3(nchunks, H), 256>>>(d_qt, kv_cache, q, d_pm, d_pl, H, S, rank, d, rope, scale);
    ml_reduce2<<<H, 1>>>(d_pm, d_pl, d_gm, d_gl, H, S);
    ml_weights<<<dim3((S + 255) / 256, H), 256>>>(d_qt, kv_cache, q, d_gm, d_gl, d_w,
                                                  H, S, rank, d, rope, scale);
    ml_latent<<<dim3((rank + 255) / 256, H), 256>>>(d_w, kv_cache, d_lat, H, S, rank, rope);
    ml_proj<<<dim3((d + 255) / 256, H), 256>>>(d_lat, W_UV, output, H, rank, d);
    cudaDeviceSynchronize();
    cudaFree(d_qt); cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_gm); cudaFree(d_gl);
    cudaFree(d_w); cudaFree(d_lat);
}
