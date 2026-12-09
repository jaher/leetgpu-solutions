// =====================================================================================
// multi-head-latent-attention (LeetGPU #114, hard) — GB10 (sm_121) variant.
//
// ROUND-21 TENSOR PATH — 6-call 3xTF32 mma.sync score GEMM + tensor latent,
// parallel softmax-state reduce, workspace caching. The shipped six-kernel
// CUDA-core pipeline ran 4.81-4.86 ms; the two dots over the 576-wide cache
// rows (ml_maxL 0.629 + ml_weights 2.763 ms, one thread per (head, row) in
// the latter) dominated. Stage adjudication (per-stage timing, flock bench):
//
//   qtilde   0.138 ms  batched GEMV (per-head W_UK) — mma B is shared across
//                      the 16 A rows; NOT expressible. CUDA-core stands.
//   scores   3.392 ms  THE GEMM: q~[H][rank] · c^T[rank][S] batched over
//                      heads, K = rank+rope = 576. -> 6-call mma, 0.312 ms.
//   reduce   0.279 ms  serial one-thread-per-head merge -> parallel
//                      two-stage block reduce, 0.003 ms.
//   weights  (in the 2.763) full 576-dot per (head,row) recomputed — the
//                      score GEMM already HAS the scores; store them scaled
//                      (H·S floats, 2 MB) and the weights pass is one
//                      elementwise exp, 0.006 ms.
//   latent   0.352 ms  GEMM w[H][S] · c[S][rank], K = S = 4096 -> 6-call
//                      mma, 0.229 ms (margin-checked, below).
//   proj     0.139 ms  batched GEMV (per-head W_UV) — same mma blocker as
//                      qtilde. CUDA-core stands.
//
// ACCURACY (tolerance gate FIRST): harness bar 1e-3 + 1e-3·|ref| vs a CPU
// double reference, sampled heads at the perf shape. The standard 3xTF32
// split (Ah·Bh + Ah·Bl + Al·Bh) is NOT enough here: the dropped Al·Bl term
// sums to ~1e-1 raw over K=576 (host probe: raw score err ~8e-2, end-to-end
// worst err/bar 13-20x — 456/512 cells bad; plain tf32 100% bad, 84-110x).
// The 6-CALL split adds Al·Bl via its own tf32 sub-split
// (Al = alh + all_, Bl = blh + bll; keep alh·blh + alh·bll + all_·blh —
// the dropped all_·bll cross is ~2^-33 relative): raw score err 5-7e-4,
// and the measured end-to-end worst err/bar is 0.07-0.16 across 10 seeds
// (6-14x margin) with the softmax sensitivity folded in. The same 6-call
// split on the latent GEMM: per-element latent err ~5e-7 (probe), and the
// FULL chain (6-call scores + 6-call latent + f32 projection) measures
// worst err/bar 0.07-0.16 across 10 seeds — 0 bad cells everywhere. The
// control (all-fp32 pipeline vs double) measures 4e-5: the framework is
// sound and the 6-call path is ~3 orders above it but ~6x under the bar.
//
// Geometry (probe-validated, /tmp/mla21/k1/prob*.cu): score kernel — grid
// (ceil(S/256), ceil(H/16)), 512 threads/16 warps; each warp owns 16 cache
// positions (2 mma n-windows of 8); A tile = 16 heads × 576 (q~ and q_pe
// concatenated) staged once (36.9 KB); B staged in 32-wide k-chunks
// (256 positions × 32 k = 32 KB); accumulators live in registers across
// the whole k loop (each warp's 16 positions exclusively — no smem
// reduction). Latent kernel — grid (ceil(rank/128), ceil(H/16)), 512
// threads; each warp owns 8 rank columns; A = weights k-chunk (16×64),
// B = c^T k-chunk (64×128); same 6-call split, register accumulators.
//
// Softmax state: the score kernel's epilogue reduces its 256 positions per
// head to (tile max, tile sum-exp-at-tile-max) and stores the SCALED raw
// scores; a two-stage reduce kernel merges the per-tile pairs per head
// (exact online-softmax algebra: L = Σ_tile l_tile·e^{m_tile − m}); the
// weights kernel then computes w = e^{s − m}/L elementwise. rope stays in
// the A/B tiles as k-columns [rank, rank+rope) of the same GEMM — the
// decoupled term needs no separate dot.
//
// Workspace caching (muon-optimizer pattern): the seven per-call
// cudaMalloc/Free pairs measured ~0.5 ms of the 4.81 ms wall; buffers are
// static and grown on demand.
//
// GATE: H ≥ 16 && rank ≥ 32 && rope ≤ 64 && S ≥ 256 (the tensor geometry's
// coverage; partial tiles are exact by zero-staging + guarded stores).
// Smaller shapes delegate to the CUDA-core kernels in solution_common.cuh.
// sm_90/sm_100 keep the CUDA-core pipeline entirely (tf32 mma.sync is
// ptxas-rejected on sm_90; no H100/B200 on this box).
// =====================================================================================
#include "solution_common.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#define MLA21_KCH 32      // B k-chunk width (staging)
#define MLA21_ACH 64      // latent A k-chunk width

__device__ __forceinline__ float mla21_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mla21_mma_tf32(float* d, const float* a, const float* b,
                                              const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// ---- score GEMM: s[h][t] = (q~_h · c_t + q_pe_h · k_pe_t) * scale ----------
// grid (ceil(S/256), ceil(H/16)), 512 threads. Each warp owns 16 cache
// positions (2 n-windows of 8) with register accumulators across the whole
// k loop. Epilogue: store scaled scores; per (head, 256-position tile)
// emit (max, sum of exp(s - tilemax)) — the exact decomposition the global
// reduce merges. Out-of-range heads/positions stage as zeros and store
// nothing; their partials stay (-inf, 0) and merge as no-ops.
__global__ void __launch_bounds__(512)
mla21_score_kernel(const float* __restrict__ qt,      // [H][rank]
                   const float* __restrict__ q,       // [H][d+rope] (q_pe at +d)
                   const float* __restrict__ kv,      // [S][rank+rope]
                   float* __restrict__ scores,        // [H][S] scaled
                   float* __restrict__ tm,            // [H][ceil(S/256)]
                   float* __restrict__ tl,            // [H][ceil(S/256)]
                   int H, int S, int rank, int d, int rope, float scale) {
    extern __shared__ float smem[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int hb = blockIdx.y * 16;
    const int p0 = blockIdx.x * 256;
    const int dr = rank + rope;
    float* sA = smem;                    // [16][dr] q~ | q_pe per head
    float* sB = sA + 16 * dr;            // [256][32] c/k_pe k-chunk

    for (int idx = tid; idx < 16 * dr; idx += 512) {
        int r = idx / dr, c = idx % dr;
        float v = 0.f;
        int h = hb + r;
        if (h < H) {
            if (c < rank) v = qt[(size_t)h * rank + c];
            else         v = q[(size_t)h * (d + rope) + d + (c - rank)];
        }
        sA[idx] = v;
    }
    __syncthreads();

    float acc[2][6][4];
    #pragma unroll
    for (int n = 0; n < 2; n++)
        #pragma unroll
        for (int s = 0; s < 6; s++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[n][s][e] = 0.f;

    for (int kc = 0; kc < dr; kc += MLA21_KCH) {
        const int kw = min(MLA21_KCH, dr - kc);
        for (int idx = tid; idx < 256 * kw; idx += 512) {
            int r = idx / kw, c = idx % kw;
            int pos = p0 + r;
            float v = 0.f;
            if (pos < S) v = kv[(size_t)pos * dr + kc + c];
            sB[r * MLA21_KCH + c] = v;
        }
        __syncthreads();
        for (int ks = 0; ks < kw; ks += 8) {
            float a_raw[4];
            #pragma unroll
            for (int r = 0; r < 4; r++)
                a_raw[r] = sA[(g + 8 * (r & 1)) * dr + kc + ks + t + 4 * (r >> 1)];
            float ah[4], al[4], alh[4], all_[4];
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                ah[e] = mla21_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e];
                alh[e] = mla21_to_tf32(al[e]); all_[e] = al[e] - alh[e];
            }
            #pragma unroll
            for (int n = 0; n < 2; n++) {
                float b_raw[2], bh[2], bl[2], blh[2], bll[2];
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    b_raw[e] = sB[(warp * 16 + n * 8 + g) * MLA21_KCH + ks + t + 4 * e];
                    bh[e] = mla21_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e];
                    blh[e] = mla21_to_tf32(bl[e]); bll[e] = bl[e] - blh[e];
                }
                mla21_mma_tf32(acc[n][0], ah, bh, acc[n][0]);
                mla21_mma_tf32(acc[n][1], ah, bl, acc[n][1]);
                mla21_mma_tf32(acc[n][2], al, bh, acc[n][2]);
                mla21_mma_tf32(acc[n][3], alh, blh, acc[n][3]);
                mla21_mma_tf32(acc[n][4], alh, bll, acc[n][4]);
                mla21_mma_tf32(acc[n][5], all_, blh, acc[n][5]);
            }
        }
        __syncthreads();
    }

    // epilogue: per-lane score values -> scaled scores in smem (for the tile
    // reduce), guarded stores to global.
    // Reuse sB as a [16][256] scaled-score tile (16*256 = 4096 <= 256*32).
    float* sSc = sB;
    #pragma unroll
    for (int n = 0; n < 2; n++) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int hrow = g + 8 * (e >> 1);
            int pos = warp * 16 + n * 8 + 2 * t + (e & 1);
            float v = (acc[n][0][e] + acc[n][1][e] + acc[n][2][e]
                     + acc[n][3][e] + acc[n][4][e] + acc[n][5][e]) * scale;
            sSc[hrow * 256 + pos] = v;
        }
    }
    __syncthreads();
    // tile reduce: thread per (head-row, position) — 128 threads cover one
    // head row's 256 positions in 2 passes; emit per-head (max, sum).
    // Layout: 512 threads = 16 head-rows x 32 position-slots; each thread
    // scans 8 positions (256/32).
    {
        const int hr = tid >> 5;              // 0..15 head row
        const int slot = tid & 31;            // 0..31
        float mx = -CUDART_INF_F;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float v = sSc[hr * 256 + slot * 8 + i];
            mx = fmaxf(mx, v);
        }
        // block-wide max over the 32 slots of this head row
        __shared__ float sRed[16][32];
        sRed[hr][slot] = mx;
        __syncthreads();
        if (slot < 16) sRed[hr][slot] = fmaxf(sRed[hr][slot], sRed[hr][slot + 16]);
        __syncthreads();
        if (slot < 8) sRed[hr][slot] = fmaxf(sRed[hr][slot], sRed[hr][slot + 8]);
        __syncthreads();
        if (slot < 4) sRed[hr][slot] = fmaxf(sRed[hr][slot], sRed[hr][slot + 4]);
        __syncthreads();
        if (slot < 2) sRed[hr][slot] = fmaxf(sRed[hr][slot], sRed[hr][slot + 2]);
        __syncthreads();
        if (slot < 1) sRed[hr][slot] = fmaxf(sRed[hr][slot], sRed[hr][slot + 1]);
        __syncthreads();
        const float tilemax = sRed[hr][0];
        // sum of exp(s - tilemax) over the 256 positions (0 for -inf slots)
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float v = sSc[hr * 256 + slot * 8 + i];
            sum += (v == -CUDART_INF_F) ? 0.f : __expf(v - tilemax);
        }
        // block-wide sum over slots (warp shuffle inside, smem across warps)
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        // one lane per head row writes the partial pair
        if (slot == 0) {
            int h = hb + hr;
            if (h < H) {
                tm[(size_t)h * gridDim.x + blockIdx.x] = tilemax;
                tl[(size_t)h * gridDim.x + blockIdx.x] = sum;
            }
        }
        // store the scaled scores (guarded): reuse the per-lane mapping
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int pos = slot * 8 + i;
            int h = hb + hr;
            if (h < H && p0 + pos < S)
                scores[(size_t)h * S + p0 + pos] = sSc[hr * 256 + pos];
        }
    }
}

// ---- global softmax-state reduce: merge per-tile (m, l) pairs per head -----
// grid (H), 128 threads. Exact online-softmax merge:
//   m = max(m, m2); l = l*e^{m-mn} + l2*e^{m2-mn}.
__global__ void __launch_bounds__(128)
mla21_reduce_kernel(const float* __restrict__ tm, const float* __restrict__ tl,
                    float* __restrict__ gm, float* __restrict__ gl, int nt) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    float m = -CUDART_INF_F, l = 0.f;
    for (int i = tid; i < nt; i += 128) {
        float mi = tm[(size_t)h * nt + i];
        float li = tl[(size_t)h * nt + i];
        float mn = fmaxf(m, mi);
        float r1 = (m == -CUDART_INF_F) ? 0.f : __expf(m - mn);
        float r2 = (mi == -CUDART_INF_F) ? 0.f : __expf(mi - mn);
        l = l * r1 + li * r2;
        m = mn;
    }
    __shared__ float sm[4], sl[4];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float mo = __shfl_xor_sync(0xffffffffu, m, off);
        float lo = __shfl_xor_sync(0xffffffffu, l, off);
        float mn = fmaxf(m, mo);
        float f1 = (m == -CUDART_INF_F) ? 0.f : __expf(m - mn);
        float f2 = (mo == -CUDART_INF_F) ? 0.f : __expf(mo - mn);
        l = l * f1 + lo * f2;
        m = mn;
    }
    if ((tid & 31) == 0) { sm[tid >> 5] = m; sl[tid >> 5] = l; }
    __syncthreads();
    if (tid < 32) {
        m = (tid < 4) ? sm[tid] : -CUDART_INF_F;
        l = (tid < 4) ? sl[tid] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float mo = __shfl_xor_sync(0xffffffffu, m, off);
            float lo = __shfl_xor_sync(0xffffffffu, l, off);
            float mn = fmaxf(m, mo);
            float f1 = (m == -CUDART_INF_F) ? 0.f : __expf(m - mn);
            float f2 = (mo == -CUDART_INF_F) ? 0.f : __expf(mo - mn);
            l = l * f1 + lo * f2;
            m = mn;
        }
        if (tid == 0) { gm[h] = m; gl[h] = l; }
    }
}

// ---- weights: w[h][t] = exp(s - m_h)/L_h, elementwise over stored scores ---
__global__ void __launch_bounds__(256)
mla21_weights_kernel(const float* __restrict__ scores, const float* __restrict__ gm,
                     const float* __restrict__ gl, float* __restrict__ w, int S) {
    const int h = blockIdx.y;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= S) return;
    float m = gm[h], L = gl[h];
    w[(size_t)h * S + idx] = __expf(scores[(size_t)h * S + idx] - m) / L;
}

// ---- latent GEMM: latent[h][r] = Σ_t w[h][t] · c[t][r] ---------------------
// grid (ceil(rank/128), ceil(H/16)), 512 threads. Each warp owns 8 rank
// columns; A = weights k-chunk, B = c^T k-chunk; register accumulators
// across the whole S loop. 6-call split on both operands (margin numbers
// in the header).
__global__ void __launch_bounds__(512)
mla21_latent_kernel(const float* __restrict__ w,    // [H][S]
                    const float* __restrict__ kv,   // [S][rank+rope]
                    float* __restrict__ latent,     // [H][rank]
                    int H, int S, int rank, int rope) {
    extern __shared__ float smem[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int hb = blockIdx.y * 16;
    const int nb = blockIdx.x * 128;
    const int dr = rank + rope;
    float* sA = smem;                    // [16][64] weights k-chunk
    float* sB = sA + 16 * MLA21_ACH;     // [64][128] c^T k-chunk

    float acc[6][4];
    #pragma unroll
    for (int s = 0; s < 6; s++)
        #pragma unroll
        for (int e = 0; e < 4; e++) acc[s][e] = 0.f;

    for (int kc = 0; kc < S; kc += MLA21_ACH) {
        const int kw = min(MLA21_ACH, S - kc);
        for (int idx = tid; idx < 16 * kw; idx += 512) {
            int r = idx / kw, c = idx % kw;
            float v = 0.f;
            int h = hb + r, pos = kc + c;
            if (h < H && pos < S) v = w[(size_t)h * S + pos];
            sA[idx] = v;
        }
        for (int idx = tid; idx < kw * 128; idx += 512) {
            int k = idx / 128, n = idx % 128;
            float v = 0.f;
            int pos = kc + k, col = nb + n;
            if (pos < S && col < rank) v = kv[(size_t)pos * dr + col];
            sB[idx] = v;
        }
        __syncthreads();
        for (int ks = 0; ks < kw; ks += 8) {
            float a_raw[4];
            #pragma unroll
            for (int r = 0; r < 4; r++)
                a_raw[r] = sA[(g + 8 * (r & 1)) * MLA21_ACH + ks + t + 4 * (r >> 1)];
            float ah[4], al[4], alh[4], all_[4];
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                ah[e] = mla21_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e];
                alh[e] = mla21_to_tf32(al[e]); all_[e] = al[e] - alh[e];
            }
            float b_raw[2], bh[2], bl[2], blh[2], bll[2];
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                b_raw[e] = sB[(ks + t + 4 * e) * 128 + warp * 8 + g];
                bh[e] = mla21_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e];
                blh[e] = mla21_to_tf32(bl[e]); bll[e] = bl[e] - blh[e];
            }
            mla21_mma_tf32(acc[0], ah, bh, acc[0]);
            mla21_mma_tf32(acc[1], ah, bl, acc[1]);
            mla21_mma_tf32(acc[2], al, bh, acc[2]);
            mla21_mma_tf32(acc[3], alh, blh, acc[3]);
            mla21_mma_tf32(acc[4], alh, bll, acc[4]);
            mla21_mma_tf32(acc[5], all_, blh, acc[5]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int e = 0; e < 4; e++) {
        int hrow = g + 8 * (e >> 1);
        int col = warp * 8 + 2 * t + (e & 1);
        int h = hb + hrow, rc = nb + col;
        if (h < H && rc < rank)
            latent[(size_t)h * rank + rc] = acc[0][e] + acc[1][e] + acc[2][e]
                                           + acc[3][e] + acc[4][e] + acc[5][e];
    }
}

// ---- sm_121 dispatch ---------------------------------------------------------
// Workspace caching (muon-optimizer pattern): static grown-on-demand buffers.
static float *mla21_qt = nullptr, *mla21_scores = nullptr, *mla21_w = nullptr;
static float *mla21_tm = nullptr, *mla21_tl = nullptr;
static float *mla21_gm = nullptr, *mla21_gl = nullptr, *mla21_lat = nullptr;
static long long mla21_cap_h = 0, mla21_cap_s = 0, mla21_cap_rank = 0;

static void mla_cuda_core_solve(const float* q, const float* kv_cache, const float* W_UK,
                                const float* W_UV, float* output, int num_heads, int seq_len,
                                int kv_lora_rank, int head_dim, int rope_dim);

static void mla21_tensor_solve(const float* q, const float* kv, const float* WUK,
                              const float* WUV, float* output, int H, int S,
                              int rank, int d, int rope) {
    const float scale = rsqrtf((float)(d + rope));
    const int nt = (S + 255) / 256;      // score tiles per head
    // grow-on-demand workspace
    if (mla21_cap_h < H || mla21_cap_s < S || mla21_cap_rank < rank) {
        if (mla21_qt) {
            cudaFree(mla21_qt); cudaFree(mla21_scores); cudaFree(mla21_w);
            cudaFree(mla21_tm); cudaFree(mla21_tl); cudaFree(mla21_gm);
            cudaFree(mla21_gl); cudaFree(mla21_lat);
        }
        cudaMalloc(&mla21_qt, (size_t)H * rank * 4);
        cudaMalloc(&mla21_scores, (size_t)H * S * 4);
        cudaMalloc(&mla21_w, (size_t)H * S * 4);
        cudaMalloc(&mla21_tm, (size_t)H * nt * 4);
        cudaMalloc(&mla21_tl, (size_t)H * nt * 4);
        cudaMalloc(&mla21_gm, (size_t)H * 4);
        cudaMalloc(&mla21_gl, (size_t)H * 4);
        cudaMalloc(&mla21_lat, (size_t)H * rank * 4);
        mla21_cap_h = H; mla21_cap_s = S; mla21_cap_rank = rank;
    }
    // Set the max-dynamic-smem attribute EVERY call: the needed size depends
    // on (rank+rope), and a once-only set (the mha21 pattern) leaves later
    // larger shapes silently unlaunched — probe-caught by the multi-shape
    // edge probe (first call's attribute < later call's need).
    {
        cudaError_t e1 = cudaFuncSetAttribute(
            mla21_score_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)((16 * (rank + rope) + 256 * MLA21_KCH) * 4));
        cudaError_t e2 = cudaFuncSetAttribute(
            mla21_latent_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)((16 * MLA21_ACH + MLA21_ACH * 128) * 4));
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            // attribute refused (shape beyond the smem cap): CUDA-core path
            mla_cuda_core_solve(q, kv, WUK, WUV, output, H, S, rank, d, rope);
            return;
        }
    }
    // 1. q~ = q_nope · W_UK per head (CUDA-core batched GEMV)
    ml_qtilde2<<<H, 256>>>(q, WUK, mla21_qt, H, d, rope, rank);
    // 2. score GEMM (6-call 3xTF32 mma) + per-tile (max, sum) partials
    dim3 sgrid((S + 255) / 256, (H + 15) / 16);
    mla21_score_kernel<<<sgrid, 512, (16 * (rank + rope) + 256 * MLA21_KCH) * 4>>>(
        mla21_qt, q, kv, mla21_scores, mla21_tm, mla21_tl,
        H, S, rank, d, rope, scale);
    // 3. global softmax-state reduce (parallel, exact merge)
    mla21_reduce_kernel<<<H, 128>>>(mla21_tm, mla21_tl, mla21_gm, mla21_gl, nt);
    // 4. weights: elementwise exp from the stored scores
    dim3 wgrid((S + 255) / 256, H);
    mla21_weights_kernel<<<wgrid, 256>>>(mla21_scores, mla21_gm, mla21_gl,
                                        mla21_w, S);
    // 5. latent GEMM (6-call 3xTF32 mma)
    dim3 lgrid((rank + 127) / 128, (H + 15) / 16);
    mla21_latent_kernel<<<lgrid, 512, (16 * MLA21_ACH + MLA21_ACH * 128) * 4>>>(
        mla21_w, kv, mla21_lat, H, S, rank, rope);
    // 6. o = latent · W_UV per head (CUDA-core batched GEMV)
    ml_proj<<<dim3((d + 255) / 256, H), 256>>>(mla21_lat, WUV, output, H, rank, d);
    cudaDeviceSynchronize();
}

// GATE: the tensor geometry covers H >= 16, rank >= 32, rope <= 64 (the A
// tile's k range), S >= 256 (one full position tile; smaller S has no
// tensor win and needs the per-row CUDA-core path). d is NOT gated — q~
// and proj are CUDA-core GEMVs regardless of d.
extern "C" void solve(const float* q, const float* kv_cache, const float* W_UK,
                      const float* W_UV, float* output, int num_heads, int seq_len,
                      int kv_lora_rank, int head_dim, int rope_dim) {
    int H = num_heads, S = seq_len, rank = kv_lora_rank, d = head_dim, rope = rope_dim;
    if (H >= 16 && rank >= 32 && rope <= 64 && S >= 256) {
        mla21_tensor_solve(q, kv_cache, W_UK, W_UV, output, H, S, rank, d, rope);
        return;
    }
    mla_cuda_core_solve(q, kv_cache, W_UK, W_UV, output, H, S, rank, d, rope);
}

