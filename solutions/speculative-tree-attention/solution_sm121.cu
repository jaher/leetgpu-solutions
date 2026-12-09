// =====================================================================================
// speculative-tree-attention (LeetGPU #132, hard) — GB10 (sm_121) variant.
//
// ROUND-21 TENSOR PATH — 3xTF32 mma.sync m16n8k8 fused flash. Key structural
// fact: every tree node attends to ALL P context tokens (only the tree part
// is node-specific), so the context contribution is a full T×P×D GEMM pair
// (QK^T then W·V) per head — 2·T·P·D·2 = 8.6 GFLOP at the perf shape
// (P=8192, T=64, H=32, D=128), i.e. a genuine tensor-core workload the
// warp-per-row kernel was executing at 0.24 TF.
//
// UNIFICATION: the tree is "one more masked key tile". The key loop runs
// over N = P + T keys; keys < P come from K_cache/V_cache (always allowed),
// keys >= P come from K_tree/V_tree with the score masked by the node's
// ancestor bitmask (ta_mask prepass, 2×uint64 per node) — non-ancestors
// get -inf, exp() gives exactly 0, so the online softmax + PV machinery is
// the IDENTICAL cross-attention flash code for both key sources. No separate
// tree pass, no per-chain dot loops.
//
// Geometry (perf shape): grid (T/64, H) = (1, 32) blocks... T=64 → grid.x=1,
// so 32 blocks of 512 threads cover the whole problem — one block per head
// streams that head's K/V ONCE (268 MB total = the KV size itself, the
// traffic floor; row-splitting would multiply it). 32 blocks on 48 SMs is
// under-occupied but each block is long-running; measured result below.
// General T: QROWS=64-row blocks, grid.x = ceil(T/64); T < 64 falls back
// to the CUDA-core kernels (grid too small to matter).
//
// Warp decode (16 warps): QK phase — wt = warp>>2 owns rows [wt*16, +16),
// kr = warp&3 owns keys [kr*16, +16) of the 64-key tile (2 n-frags × 16
// k-steps × 3 (3xTF32) = 96 mma/warp/tile). PV phase — the SAME warp owns
// rows [wt*16, +16) × dims [dr*32, +32) where dr = warp&3, and accumulates
// ALL 64 keys of the tile in its own registers (4 d-frags × 8 k-steps × 3 =
// 96 mma/warp/tile; accumulators never split across warps — the
// multi-head-cross-attention KTILE=64 lesson). K and V tiles SHARE one smem
// buffer (QK consumes K, syncthreads, PV stages V transposed into the same
// storage); the score tile is updated in place (thread-per-row softmax pass
// overwrites scores with exp weights).
//
// ACCURACY (tolerance gate): harness bar is 1e-4 + 1e-4·|ref| against a
// double reference. Host probe (/tmp/sta21/probe_tol2.cpp) at the harness's
// input scales: plain tf32 QK at D=128 leaves worst raw score error
// 4.1e-4 (sc=1) / 1.4e-2 (sc=6) after the 1/sqrt(D) scale — over the bar
// before the softmax even acts. 3xTF32 split-precision (hi = tf32(x),
// lo = x - hi; C = Ah·Bh + Ah·Bl + Al·Bh) measures 4.9e-8 / 2.3e-6 —
// 3-4 orders under it. PV uses the same 3x split on (weights, V).
// =====================================================================================
#include "solution_common.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#define STA_QROWS 64
#define STA_KTILE 64
#define STA_D 128

__device__ __forceinline__ float sta_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void sta_mma_tf32(float* d, const float* a, const float* b,
                                            const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// grid (ceil(T/64), H), 512 threads. Requires D == 128, T <= 128 (mask is
// 2×uint64 per node). Out-of-range query rows stage as zeros (their softmax
// state stays -inf/0 → no store); out-of-range or non-ancestor keys mask to
// -inf (exp → exactly 0 weight). Partial tiles at any P are therefore exact.
__global__ void __launch_bounds__(512)
sta_tensor_kernel(const float* __restrict__ Q, const float* __restrict__ Kc,
                  const float* __restrict__ Vc, const float* __restrict__ Kt,
                  const float* __restrict__ Vt,
                  const unsigned long long* __restrict__ mask,
                  float* __restrict__ out, int P, int T, int H, float scale) {
    extern __shared__ float smem[];
    float* sQ  = smem;                          // [64][128] query rows
    float* sKV = sQ + STA_QROWS * STA_D;        // [64][128] K tile, then V^T
    float* sSc = sKV + STA_KTILE * STA_D;       // [64][64] scores -> weights (in place)
    float* sM  = sSc + STA_QROWS * STA_KTILE;   // [64] running max
    float* sL  = sM + STA_QROWS;                // [64] running sum
    float* sRs = sL + STA_QROWS;                // [64] this-tile rescale

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int h = blockIdx.y;
    const int row0 = blockIdx.x * STA_QROWS;
    const int wt = warp >> 2;                   // 16-row A tile 0..3
    const int kr = warp & 3;                    // key/dim role 0..3

    // ---- stage Q rows (zeros out of range) + init softmax state
    for (int idx = tid; idx < STA_QROWS * STA_D; idx += 512) {
        int r = idx / STA_D, c = idx % STA_D;
        int gi = row0 + r;
        float v = 0.f;
        if (gi < T) v = Q[((size_t)gi * H + h) * STA_D + c];
        sQ[r * STA_D + c] = v;
    }
    for (int idx = tid; idx < STA_QROWS; idx += 512) {
        sM[idx] = -CUDART_INF_F;
        sL[idx] = 0.f;
    }
    __syncthreads();

    // PV register accumulators: warp (wt, kr) covers rows [wt*16, +16) ×
    // dims [kr*32, +32) — 4 d-frags of 8 × 3 (main + 2 corrections). All
    // 64 keys of each k-tile accumulate HERE, in one warp's registers.
    float pvm[4][4], pv1[4][4], pv2[4][4];
    #pragma unroll
    for (int f = 0; f < 4; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) { pvm[f][e] = 0.f; pv1[f][e] = 0.f; pv2[f][e] = 0.f; }

    // Key loop, two phases so a tile NEVER straddles the ctx/tree boundary
    // (a straddling tile would read tree rows from K_cache — probe-caught):
    //   phase 1: context keys [0, P) in 64-key tiles (tail masked -inf)
    //   phase 2: tree keys [0, T) in 64-key tiles (ancestor-bit masked -inf)
    // The tile body is identical for both phases (source + mask differ).
    const int NTILES = (P + STA_KTILE - 1) / STA_KTILE +
                       (T + STA_KTILE - 1) / STA_KTILE;
    for (int tile = 0; tile < NTILES; tile++) {
        const bool tree_tile = tile >= (P + STA_KTILE - 1) / STA_KTILE;
        const int kbase = tree_tile
            ? (tile - (P + STA_KTILE - 1) / STA_KTILE) * STA_KTILE
            : tile * STA_KTILE;
        const int lim = tree_tile ? T : P;      // exclusive bound of this phase
        const int tn = min(STA_KTILE, lim - kbase);
        const float* Ksrc = tree_tile ? Kt : Kc;
        // ---- stage K tile (rows = keys, cols = D slice of head h)
        for (int idx = tid; idx < STA_KTILE * STA_D; idx += 512) {
            int r = idx / STA_D, c = idx % STA_D;
            int pos = kbase + r;
            float v = 0.f;
            if (r < tn)
                v = Ksrc[((size_t)pos * H + h) * STA_D + c];
            sKV[r * STA_D + c] = v;
        }
        __syncthreads();

        // ---- QK phase: warp (wt, kr) covers keys [kr*16, +16) for rows
        // [wt*16, +16) — TWO mma n-windows (nh 0/1) of 8 keys each.
        // Fragment layout (maptest-validated family geometry): A reg r ->
        // (row = g + 8*(r&1), k = t + 4*(r>>1)); B row = key index.
        {
            float cm[2][4], c1[2][4], c2[2][4];
            #pragma unroll
            for (int nh = 0; nh < 2; nh++)
                #pragma unroll
                for (int e = 0; e < 4; e++) { cm[nh][e] = 0.f; c1[nh][e] = 0.f; c2[nh][e] = 0.f; }
            #pragma unroll
            for (int ks = 0; ks < 16; ks++) {
                float a_raw[4], b_raw[2][2];
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    a_raw[r] = sQ[(wt * 16 + g + 8 * (r & 1)) * STA_D +
                                  ks * 8 + t + 4 * (r >> 1)];
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    b_raw[nh][0] = sKV[(kr * 16 + nh * 8 + g) * STA_D + ks * 8 + t];
                    b_raw[nh][1] = sKV[(kr * 16 + nh * 8 + g) * STA_D + ks * 8 + t + 4];
                }
                float ah[4], al[4], bh[2][2], bl[2][2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = sta_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int e = 0; e < 2; e++) { bh[nh][e] = sta_to_tf32(b_raw[nh][e]); bl[nh][e] = b_raw[nh][e] - bh[nh][e]; }
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    sta_mma_tf32(cm[nh], ah, bh[nh], cm[nh]);
                    sta_mma_tf32(c1[nh], ah, bl[nh], c1[nh]);
                    sta_mma_tf32(c2[nh], al, bh[nh], c2[nh]);
                }
            }
            #pragma unroll
            for (int nh = 0; nh < 2; nh++) {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    int row = wt * 16 + g + 8 * (e >> 1);
                    int kcol = kr * 16 + nh * 8 + 2 * t + (e & 1);
                    float v = (cm[nh][e] + c1[nh][e] + c2[nh][e]) * scale;
                    // mask: out-of-range keys -inf; tree keys need the ancestor bit
                    bool allowed = kcol < tn;
                    if (allowed && tree_tile) {
                        int bit = kbase + kcol;  // tree node index 0..T-1
                        int node = row0 + row;   // mask is indexed by NODE
                        unsigned long long bits =
                            (bit < 64) ? mask[2 * node] : mask[2 * node + 1];
                        allowed = ((bits >> (bit & 63)) & 1ULL) != 0ULL;
                    }
                    sSc[row * STA_KTILE + kcol] = allowed ? v : -CUDART_INF_F;
                }
            }
        }
        __syncthreads();

        // ---- softmax update: thread per row over the full 64-col tile.
        // mn = max(m, max_k s); rs = exp(m - mn); L = L*rs + sum exp(s - mn);
        // weights overwrite scores in place (exp(s - mn), 0 for masked).
        for (int rr = tid; rr < STA_QROWS; rr += 512) {
            int gi = row0 + rr;
            if (gi >= T) continue;
            float* sc = sSc + rr * STA_KTILE;
            float m0 = sM[rr];
            float mx = m0;
            for (int kk = 0; kk < STA_KTILE; kk++) mx = fmaxf(mx, sc[kk]);
            float sum = 0.f;
            for (int kk = 0; kk < STA_KTILE; kk++) {
                float e = __expf(sc[kk] - mx);
                sc[kk] = e;
                sum += e;
            }
            float rs = (m0 == -CUDART_INF_F) ? 0.f : __expf(m0 - mx);
            sM[rr] = mx;
            sL[rr] = sL[rr] * rs + sum;
            sRs[rr] = rs;
        }
        __syncthreads();

        // ---- rescale PV accumulators for the rows this lane holds, then
        // stage V^T into the shared K/V buffer and accumulate this tile.
        {
            float rs0 = sRs[wt * 16 + g];
            float rs1 = sRs[wt * 16 + g + 8];
            #pragma unroll
            for (int f = 0; f < 4; f++) {
                pvm[f][0] *= rs0; pvm[f][1] *= rs0; pvm[f][2] *= rs1; pvm[f][3] *= rs1;
                pv1[f][0] *= rs0; pv1[f][1] *= rs0; pv1[f][2] *= rs1; pv1[f][3] *= rs1;
                pv2[f][0] *= rs0; pv2[f][1] *= rs0; pv2[f][2] *= rs1; pv2[f][3] *= rs1;
            }
        }
        __syncthreads();                        // K tile consumed; reuse buffer
        {
            const float* Vsrc = tree_tile ? Vt : Vc;
            // V^T: [dim][krow] so the mma B-fragment reads k from the fast
            // index (dbg13-validated family geometry)
            for (int idx = tid; idx < STA_KTILE * STA_D; idx += 512) {
                int r = idx / STA_D, c = idx % STA_D;   // r = key row, c = dim
                int pos = kbase + r;
                float v = 0.f;
                if (r < tn)
                    v = Vsrc[((size_t)pos * H + h) * STA_D + c];
                sKV[c * STA_KTILE + r] = v;
            }
        }
        __syncthreads();
        {
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4];
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    a_raw[r] = sSc[(wt * 16 + g + 8 * (r & 1)) * STA_KTILE +
                                   ks * 8 + t + 4 * (r >> 1)];
                float ah[4], al[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = sta_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int df = 0; df < 4; df++) {
                    int dim = kr * 32 + df * 8 + g;
                    float b_raw[2];
                    b_raw[0] = sKV[dim * STA_KTILE + ks * 8 + t];
                    b_raw[1] = sKV[dim * STA_KTILE + ks * 8 + t + 4];
                    float bh[2], bl[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) { bh[e] = sta_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                    sta_mma_tf32(pvm[df], ah, bh, pvm[df]);
                    sta_mma_tf32(pv1[df], ah, bl, pv1[df]);
                    sta_mma_tf32(pv2[df], al, bh, pv2[df]);
                }
            }
        }
        __syncthreads();
    }

    // ---- merge corrections, store O = acc / L. Lane (g,t) reg e holds cell
    // (row = wt*16 + g + 8*(e>>1), dim = kr*32 + df*8 + 2t + (e&1)).
    #pragma unroll
    for (int df = 0; df < 4; df++) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int row = wt * 16 + g + 8 * (e >> 1);
            int dim = kr * 32 + df * 8 + 2 * t + (e & 1);
            int gi = row0 + row;
            if (gi < T) {
                float L = sL[row];
                float acc = pvm[df][e] + pv1[df][e] + pv2[df][e];
                out[((size_t)gi * H + h) * STA_D + dim] = acc / L;
            }
        }
    }
}

// smem (floats): sQ 64*128 = 8192; sKV 64*128 = 8192 (K/V shared);
// sSc 64*64 = 4096; state 3*64 = 192 — total 20672 floats = 82,688 B
// (needs the >48KB opt-in; under the GB10's 99KB cap).
static bool sta_attr_done = false;
static void sta_tensor_launch(const float* Q, const float* Kc, const float* Vc,
                             const float* Kt, const float* Vt,
                             const unsigned long long* mask, float* out,
                             int P, int T, int H) {
    const size_t smem_bytes = (size_t)(STA_QROWS * STA_D + STA_KTILE * STA_D +
                                      STA_QROWS * STA_KTILE + 3 * STA_QROWS) * 4;
    if (!sta_attr_done) {
        cudaFuncSetAttribute(sta_tensor_kernel,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        sta_attr_done = true;
    }
    float scale = rsqrtf((float)STA_D);
    dim3 grid((T + STA_QROWS - 1) / STA_QROWS, H);
    sta_tensor_kernel<<<grid, 512, smem_bytes>>>(Q, Kc, Vc, Kt, Vt, mask, out,
                                                P, T, H, scale);
}

// sm_121 dispatch: 3xTF32 tensor flash for D == 128 (the perf shape's head
// width) and 32 <= T <= 128; the shipped CUDA-core kernels for everything
// else (odd D, small T, T > 128 where the 2×uint64 mask no longer covers).
extern "C" void solve(const float* Q, const float* K_cache,
                      const float* V_cache, const float* K_tree,
                      const float* V_tree, const int* parents, float* output,
                      int P, int T, int H, int D) {
    unsigned long long* d_mask = sta_alloc_mask(parents, T);
    if (D == 128 && T >= 32 && T <= 128) {
        sta_tensor_launch(Q, K_cache, V_cache, K_tree, V_tree, d_mask,
                         output, P, T, H);
        cudaDeviceSynchronize();
        cudaFree(d_mask);
        return;
    }
    sta_cuda_core_solve(Q, K_cache, V_cache, K_tree, V_tree, parents,
                       output, P, T, H, D, d_mask);
}
