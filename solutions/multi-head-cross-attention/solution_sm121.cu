// =====================================================================================
// multi-head-cross-attention (LeetGPU #26, hard) — GB10 (sm_121) variant.
// Encoder-decoder cross-attention: decoder queries Q (M,H,D) attend to ALL
// encoder keys/values K/V (N,H,D) — non-causal, M != N allowed. Layout
// (position, head, dim): element [p,h,d] at ((p*H + h)*D + d). Perf shape
// M=1024, N=2048, H=16, D=128 — 17.2 GFLOP.
//
// ROUND-18 TENSOR PATH — 3xTF32 mma.sync m16n8k8 fused flash for D=128:
// one block covers 32 query rows of ONE head (grid.x = M/32, grid.y = H)
// as two 16-row A tiles. QK^T and PV both run as mma.sync with the
// online-softmax state (m, L, rescale) in smem between the phases; the
// K/V tile (32 keys) is staged once per block for both tiles. Warp decode
// within a block: tile = warp>>3 (which 16-row tile), krole = (warp>>1)&3
// (QK key chunk), drole = krole^(warp&1) (PV dim quarter) — every QK
// (tile, krole) and PV (tile, drole) assignment is covered, each held by
// exactly 2 warps (2x duplicate work — down from the 4x of a 16-row-block
// design), and crucially each PV warp accumulates ALL 32 keys of its
// 32-dim slice in its own registers (accumulators are never split across
// warps — the KTILE=64 probe's lesson: a key-split PV with no combine
// step produces last-writer-wins garbage, 15851/16384 cells bad).
//
// ACCURACY (tolerance gate): the harness checks 2e-3 + 2e-3*|ref|
// against a double reference. Plain tf32 QK products at D=128 measure
// ~2.3e-1 worst raw score error on N(0,1) inputs (host probe,
// /tmp/mhca18/probe_tol.cpp) — 100x over the bar; the softmax does NOT
// divide it out (end-to-end worst |dout|/bar 5.6). 3xTF32
// split-precision (hi = tf32(x), lo = x - hi; C = Ah*Bh + Ah*Bl + Al*Bh,
// the matrix-multiplication T52 scheme) measures 3.5e-5 raw and the
// full fused kernel 0/16384 sampled cells outside the bar at the perf
// shape, and 0 bad at M=512/127/33/16/8/1, N=33/1, H=1/4/64 edge
// shapes (/tmp/mhca18/probe_qr32.cu). PV uses the same 3xTF32 split on
// (weights, V).
//
// All other shapes (D != 128, D % 4 != 0) fall through to the shipped
// CUDA-core kernels in solution_common.cuh (mhca_cuda_core_solve) —
// those are GEMV/degenerate shapes where the tensor path has no coverage.
// sm_90/sm_100 keep the CUDA-core kernels entirely (mma.sync tf32 PTX is
// ptxas-rejected on sm_90; no H100/B200 on this box).
// =====================================================================================
#include "solution_common.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

// ROUND-27: ported the multi-head-attention (5.73 TF) no-dup geometry to the
// D=128 cross-attention layout. The round-18 kernel used 32-row blocks with a
// (tile, krole, drole) decode in which every QK (tile, krole) assignment is held
// by TWO warps — 2x duplicate QK work. Phase attribution at the perf shape
// (M=1024 N=2048 H=16 D=128, 7.278 ms) put 71% of runtime in the QK phase
// (QK-only 5.20 ms, +PV 5.59 ms, softmax ~free) and the QK-only SASS is
// overhead-bound (LOP3 139 + FADD 106 + LDS 104 + FSETP 102 + SEL 98 vs HMMA
// 48) — the 3xTF32 split arithmetic plus the duplicate work. The new geometry
// tiles the score tile exactly once: 64 query rows x 64 keys, 16 warps as
// trow = warp>>2 (16-row band) x role = warp&3 (16-key chunk), 4x4 = 16
// distinct sub-tiles, no duplication. QK k-dim is D=128 (16 k-steps); PV covers
// all 128 dims with 4 df n-windows of 8 per warp (role*32 + df*8). Softmax uses
// the sibling's 4-lane-per-row split (64 rows x 4 lanes = 256 lanes active)
// instead of one-thread-per-row over 32 cols.
#define MHT_QROWS 64
#define MHT_KTILE 64
#define MHT_D 128

__device__ __forceinline__ float mht_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mht_mma_tf32(float* d, const float* a, const float* b,
                                            const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// grid (ceil(M/64), H), 512 threads. Requires D == 128. Layout (pos, head,
// dim): [p,h,d] at ((p*H + h)*D + d). Out-of-range q rows stage as zeros;
// out-of-range keys mask to -inf (exp -> 0), so partial tiles at any M/N are
// exact.
//
// Warp decode (no duplication — the round-18 (tile,krole,drole) decode held
// every QK assignment in 2 warps): trow = warp>>2 owns rows [trow*16, +16)
// (ONE 16-row m-fragment); role = warp&3 owns keys [role*16, +16) in QK and
// dims [role*16, +16) and [role*16+64, +16) in PV. The 4x4 warp grid tiles the
// 64x64 score tile exactly once.
__global__ void __launch_bounds__(512)
mht_tensor_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                  const float* __restrict__ V, float* __restrict__ out,
                  int M, int N, int H, float scale) {
    extern __shared__ float smem[];
    // Shared K/V buffer: K tile [64][128] is staged and consumed by QK, then
    // the SAME storage is re-staged as V^T [128][64] for PV (the sibling's
    // pattern — K is dead after QK, so the buffer is reusable). sW aliases sSc:
    // the softmax overwrites each score with its exp weight in place.
    float* sQ  = smem;                        // [64][128] query rows
    float* sKV = sQ + MHT_QROWS * MHT_D;      // [64][128] K tile, then V^T [128][64]
    float* sSc = sKV + MHT_KTILE * MHT_D;     // [64][64] score tile == exp weights
    float* sW  = sSc;                         // alias: weights overwrite scores
    float* sM  = sSc + MHT_QROWS * MHT_KTILE; // [64] running max
    float* sL  = sM + MHT_QROWS;              // [64] running sum
    float* sRs = sL + MHT_QROWS;              // [64] this-tile rescale

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int h = blockIdx.y;
    const int row0 = blockIdx.x * MHT_QROWS;
    const int trow = warp >> 2;               // 16-row band 0..3
    const int role = warp & 3;                // 16-key / 16-dim chunk 0..3

    // ---- stage Q rows (zeros out of range) + init softmax state
    for (int idx = tid; idx < MHT_QROWS * MHT_D; idx += 512) {
        int r = idx / MHT_D, c = idx % MHT_D;
        int i = row0 + r;
        float v = 0.f;
        if (i < M) v = Q[((size_t)i * H + h) * MHT_D + c];
        sQ[r * MHT_D + c] = v;
    }
    for (int idx = tid; idx < MHT_QROWS; idx += 512) {
        sM[idx] = -CUDART_INF_F;
        sL[idx] = 0.f;
    }
    __syncthreads();

    // PV register accumulators: warp (trow, role) covers rows [trow*16, +16)
    // x dims [role*32, +32) — 1 mf x 4 df n-windows of 8 dims x 3 (3xTF32).
    // All 64 keys of each k-tile accumulate HERE, in one warp's registers —
    // never split across warps.
    float pvm[4][4], pv1[4][4], pv2[4][4];
    #pragma unroll
    for (int f = 0; f < 4; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) { pvm[f][e] = 0.f; pv1[f][e] = 0.f; pv2[f][e] = 0.f; }

    for (int k0 = 0; k0 < N; k0 += MHT_KTILE) {
        const int tn = min(MHT_KTILE, N - k0);
        // ---- stage K tile into the shared buffer; per-head via (pos*H + h)*D.
        // V^T is staged later into the SAME buffer once QK has consumed K.
        for (int idx = tid; idx < MHT_KTILE * MHT_D; idx += 512) {
            int r = idx / MHT_D, c = idx % MHT_D;
            int pos = k0 + r;
            float kv = 0.f;
            if (r < tn) kv = K[((size_t)pos * H + h) * MHT_D + c];
            sKV[r * MHT_D + c] = kv;
        }
        __syncthreads();

        // ---- QK phase: warp (trow, role) covers rows [trow*16, +16) x keys
        // [role*16, +16) — 1 mf x 2 n-windows of 8, k-dim D=128 = 16 k-steps,
        // x 3 (3xTF32). The 4x4 warp grid tiles the 64x64 score tile once.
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
                for (int r = 0; r < 4; r++) {
                    // fragment layout (maptest/dbg16warp-validated): reg r
                    // holds cell (row = g + 8*(r&1), k = t + 4*(r>>1))
                    int row = trow * 16 + g + 8 * (r & 1);
                    a_raw[r] = sQ[row * MHT_D + ks * 8 + t + 4 * (r >> 1)];
                }
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    b_raw[nh][0] = sKV[(role * 16 + nh * 8 + g) * MHT_D + ks * 8 + t];
                    b_raw[nh][1] = sKV[(role * 16 + nh * 8 + g) * MHT_D + ks * 8 + t + 4];
                }
                float ah[4], al[4], bh[2][2], bl[2][2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = mht_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int e = 0; e < 2; e++) { bh[nh][e] = mht_to_tf32(b_raw[nh][e]); bl[nh][e] = b_raw[nh][e] - bh[nh][e]; }
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    mht_mma_tf32(cm[nh], ah, bh[nh], cm[nh]);
                    mht_mma_tf32(c1[nh], ah, bl[nh], c1[nh]);
                    mht_mma_tf32(c2[nh], al, bh[nh], c2[nh]);
                }
            }
            #pragma unroll
            for (int nh = 0; nh < 2; nh++)
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    int row = trow * 16 + g + 8 * (e >> 1);
                    int kcol = role * 16 + nh * 8 + 2 * t + (e & 1);
                    float v = (cm[nh][e] + c1[nh][e] + c2[nh][e]) * scale;
                    sSc[row * MHT_KTILE + kcol] =
                        (k0 + kcol < N) ? v : -CUDART_INF_F;
                }
        }
        __syncthreads();

        // ---- online softmax update, 4 lanes per row (each row's 64 cols split
        // as 4 x 16; xor-1/2 tree combine). The shuffle tree is UNIFORM across
        // the warp — only loads/stores are gated (a divergent full-mask shuffle
        // deadlocks at small M, the sibling's N=1 lesson). mn = max(m, max_k s);
        // rs = exp(m - mn); L = L*rs + sum exp(s - mn); weights overwrite scores
        // in place.
        // QROWS=64 but 16 warps x 8 rows = 128 row-slots: warps 8..15 would read
        // sSc[64..127], past the 64-row buffer. They participate in the uniform
        // shuffle tree (so the tree never diverges) but are clamped to row 0 and
        // gated off every load/store by `row_ok`.
        {
            const int gl = lane >> 2;
            const int sub = lane & 3;
            const int rr_raw = warp * 8 + gl;
            const bool row_ok = (rr_raw < MHT_QROWS);
            const int rr = row_ok ? rr_raw : 0;
            int gi = row0 + rr;
            float* sc = sSc + rr * MHT_KTILE + sub * 16;
            float m0 = row_ok ? sM[rr] : -CUDART_INF_F;
            float mx = m0;
            if (row_ok)
                for (int kk = 0; kk < 16; kk++) mx = fmaxf(mx, sc[kk]);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            float sum = 0.f;
            if (row_ok && gi < M) {
                for (int kk = 0; kk < 16; kk++) {
                    float e = (sc[kk] == -CUDART_INF_F) ? 0.f : __expf(sc[kk] - mx);
                    sc[kk] = e;
                    sum += e;
                }
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            float rs = (m0 == -CUDART_INF_F) ? 0.f : __expf(m0 - mx);
            if (row_ok && gi < M && sub == 0) {
                sM[rr] = mx;
                sL[rr] = sL[rr] * rs + sum;
                sRs[rr] = rs;
            }
        }
        __syncthreads();

        // ---- K tile consumed by QK; re-stage the SAME shared buffer as V^T
        // ([dim][krow], k in the fast index). The barrier above guarantees
        // every warp finished reading K before this overwrite.
        for (int idx = tid; idx < MHT_KTILE * MHT_D; idx += 512) {
            int r = idx / MHT_D, c = idx % MHT_D;
            int pos = k0 + r;
            float vv = 0.f;
            if (r < tn) vv = V[((size_t)pos * H + h) * MHT_D + c];
            sKV[c * MHT_KTILE + r] = vv;
        }
        __syncthreads();

        // ---- rescale PV accumulators for the rows this lane holds (rows g and
        // g+8 of the 16-row band), then accumulate this tile's PV. The
        // correction accumulators merge ONCE per k-tile (the T52 trap).
        {
            float rs0 = sRs[trow * 16 + g];
            float rs1 = sRs[trow * 16 + g + 8];
            #pragma unroll
            for (int f = 0; f < 4; f++) {
                pvm[f][0] *= rs0; pvm[f][1] *= rs0; pvm[f][2] *= rs1; pvm[f][3] *= rs1;
                pv1[f][0] *= rs0; pv1[f][1] *= rs0; pv1[f][2] *= rs1; pv1[f][3] *= rs1;
                pv2[f][0] *= rs0; pv2[f][1] *= rs0; pv2[f][2] *= rs1; pv2[f][3] *= rs1;
            }
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4];
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    int row = trow * 16 + g + 8 * (r & 1);
                    a_raw[r] = sW[row * MHT_KTILE + ks * 8 + t + 4 * (r >> 1)];
                }
                float ah[4], al[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = mht_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int df = 0; df < 4; df++) {
                    int dim = role * 32 + df * 8 + g;   // 4 n-windows of 8 dims per role
                    float b_raw[2];
                    // V is staged transposed ([dim][krow]); the hardware
                    // takes k from the fast index — dbg13-validated
                    b_raw[0] = sKV[dim * MHT_KTILE + ks * 8 + t];
                    b_raw[1] = sKV[dim * MHT_KTILE + ks * 8 + t + 4];
                    float bh[2], bl[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) { bh[e] = mht_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                    mht_mma_tf32(pvm[df], ah, bh, pvm[df]);
                    mht_mma_tf32(pv1[df], ah, bl, pv1[df]);
                    mht_mma_tf32(pv2[df], al, bh, pv2[df]);
                }
            }
        }
        __syncthreads();
    }

    // ---- merge corrections and store O = acc / L. Lane (g,t) reg e of df
    // holds cell (row = trow*16 + g + 8*(e>>1), dim = role*32 + df*8 + 2t +
    // (e&1)).
    {
        #pragma unroll
        for (int df = 0; df < 4; df++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int row = trow * 16 + g + 8 * (e >> 1);
                int dim = role * 32 + df * 8 + 2 * t + (e & 1);
                int gi = row0 + row;
                if (gi < M) {
                    float L = sL[row];
                    float acc = pvm[df][e] + pv1[df][e] + pv2[df][e];
                    out[((size_t)gi * H + h) * MHT_D + dim] = acc / L;
                }
            }
        }
    }
}

// smem layout (floats): sQ 64*128 = 8192; sKV 64*128 = 8192 (K tile, then
// re-staged as V^T [128][64] = 8192 — same storage, K dead after QK); sSc/sW
// 64*64 = 4096 (weights overwrite scores in place); state 3*64 = 192 — total
// 20672 floats = 82,688 B (needs the >48KB opt-in; under the GB10's 99KB cap).
static bool mht_attr_done = false;
static void mht_solve(const float* Q, const float* K, const float* V,
                      float* output, int M, int N, int H) {
    const size_t smem_bytes = (size_t)(MHT_QROWS * MHT_D + MHT_KTILE * MHT_D +
                                      MHT_QROWS * MHT_KTILE + 3 * MHT_QROWS) * 4;
    if (!mht_attr_done) {
        cudaFuncSetAttribute(mht_tensor_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        mht_attr_done = true;
    }
    float scale = rsqrtf((float)MHT_D);
    dim3 grid((M + MHT_QROWS - 1) / MHT_QROWS, H);
    mht_tensor_kernel<<<grid, 512, smem_bytes>>>(Q, K, V, output,
                                                M, N, H, scale);
    cudaDeviceSynchronize();
}

// sm_121 dispatch: tensor path for D == 128 (the perf shape's head width;
// partial M/N tiles are exact by zero-staging + -inf masking), shipped
// CUDA-core kernels for everything else.
extern "C" void solve(const float* Q, const float* K, const float* V,
                      float* output, int M, int N, int H, int D) {
    if (D == 128) {
        mht_solve(Q, K, V, output, M, N, H);
        return;
    }
    mhca_cuda_core_solve(Q, K, V, output, M, N, H, D);
}
