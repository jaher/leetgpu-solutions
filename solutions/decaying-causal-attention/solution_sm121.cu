// =====================================================================================
// decaying-causal-attention (LeetGPU #92, medium) — GB10 (sm_121) variant.
// output = (Q·K^T/sqrt(D) ⊙ D_decay)·V, D_decay[n,m] = gamma^(n-m) for
// m <= n else 0 — NO softmax (RetNet's parallel retention form).
// Perf shape N=4096, D=64, gamma=0.9.
//
// ROUND-21 TENSOR PATH — 6-call 3xTF32 mma.sync m16n8k8 fused double-GEMM.
// The shipped CUDA-core register-blocked kernel ran both GEMMs on CUDA
// cores at ~2.5 TF effective; the decay structure is two dense GEMMs with
// an elementwise mask between them — exactly the family's flash-loop
// shape minus the softmax. 64 query rows per block, 16 warps/512 threads,
// 64-key tiles; warp (wt=warp>>2, kr=warp&3) covers rows [wt*16,+16) x
// keys [kr*16,+16) in the QK phase and rows [wt*16,+16) x dims
// [kr*16,+16) in the PV phase (D=64 -> 2 dim fragments of 8); every PV
// accumulator lives whole in one warp's registers (the family's
// KTILE=64 lesson). K and V^T tiles share one smem buffer; the decayed
// score tile lives in smem for the cross-warp key-slice exchange (the
// 4 key slices sit in 4 different warps after QK — structural, same as
// the family kernels).
//
// DECAY (the load-bearing piece): gamma^(n-m) is RANK-1 in (n,m):
//   gamma^(n-m) = A(row,tile) * B(key) with A = gamma^(n-k0-63),
//   B = gamma^(63-c) — and elementwise row/col scaling COMMUTES through
// the dot product, so the factors fold into the mma OPERANDS (A into the
// Q A-fragment, B into the K B-fragment) and the QK mma emits
// already-decayed scores. The epilogue applies only the causal mask
// (select 0) and 1/sqrt(D). Cost: 2 ex2 per lane per tile for A + a
// per-lane-constant B pair (2 ex2 total) — instead of one ex2 per score
// cell (8.4M at the perf shape). The per-cell ex2 variant measures
// 0.807 ms; the fold 0.783 ms (-3%) — and both are ~2.2x the shipped
// CUDA-core kernel's 1.70 ms.
//
// ACCURACY (tolerance gate): harness bar 1e-3 + 1e-3|ref| vs a CPU
// double reference. 6-call 3xTF32 split (hi/lo + lo sub-split, only the
// ~2^-33 all_·bll cross dropped — the MLA/attention-with-sinks lesson:
// the STANDARD 3x split's dropped Al·Bl term is NOT negligible over
// K=64..N accumulations) on BOTH GEMMs. Full-kernel probes vs the
// double reference, worst err/bar: gamma=0.9 N=1024 0.0021, gamma=0.99
// 0.0066, gamma=0.8 0.0018, gamma=1.0 0.0700 (the gamma=1 no-decay
// case's fp32-cancellation floor — the fp32-seq control measures the
// same 0.0317-0.07 class), N=65/64/63/1 straddles 0.0001-0.0013 —
// 0 bad cells at every probed shape/gamma/seed. Host fold-numerics
// checker: per-cell worst rel dev 1.5e-7 at gamma in {0.75,0.8,0.85,
// 0.9,0.95,0.99}, 0 cells over the cell-bar (the A-factor underflow
// band lands at |value| ~1e-40, four orders under the absolute bar).
//
// GATE: tensor path for D == 64 only (the perf shape's width; the mma
// fragment staging assumes 64-wide rows). gamma >= 0.75 takes the FOLD
// (B = gamma^-63 <= 2^63 representable, measured rel ~1.5e-7); gamma <
// 0.75 keeps the per-cell ex2 epilogue in the same tensor kernel
// (correct — probes at gamma=0.5 measure 0 bad cells — just without the
// fold's operand-level factoring). Every other D delegates to the
// CUDA-core fused regblock / two-kernel path in solution_common.cuh
// (dca_cuda_core_solve). sm_90/sm_100 keep the CUDA-core path for every
// shape (tf32 mma.sync is ptxas-rejected on sm_90; no H100/B200 on
// this box — the family's established split).
//
// smem (floats): sQ 64*64 + sKV 64*64 + sSc 64*64 = 12288 floats =
// 49,152 B (needs the >48KB opt-in; under the GB10's 99KB cap). The
// attribute is set PER CALL (the MLA probe lesson: a once-only
// SetAttribute leaves later shapes silently unlaunched).
//
// PERFORMANCE (GB10, perf shape N=4096 D=64 gamma=0.9, best of 5,
// under flock): shipped CUDA-core regblock 1.695-1.707 ms; tensor fold
// 0.783-0.795 ms (-53.6%, ~19.6 GFLOP of mma work at ~25 TF
// effective). Floor split (ablation probes): staging-only 0.237 ms,
// QK-mma-marginal ~0.24 ms, PV-mma-marginal ~0.25 ms, decay-scan
// residue ~0.05 ms — the smem score-tile exchange and K/V staging are
// the remaining floor. 128-row blocks (MHA geometry) SPILL (632B stack,
// 1068B spill stores) and measure 1.53 ms (6-call) / 1.17 ms (3x-QK) —
// the 64-row shape wins; cp.async double-buffering would exceed the 99KB
// smem cap.
// =====================================================================================
#include "solution_common.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#define DCA21_QROWS 64
#define DCA21_KTILE 64
#define DCA21_D 64

__device__ __forceinline__ float dca21_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void dca21_mma_tf32(float* d, const float* a, const float* b,
                                              const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
__device__ __forceinline__ float dca21_ex2(float x) {
    float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r;
}

// FOLD: template on whether the rank-1 decay factors fold into the mma
// operands (gamma >= 0.75). The non-fold path applies gamma^(n-m) per
// score cell in the epilogue (ex2 of a nonpositive exponent — exact
// underflow behavior identical to the reference's pow).
template <int FOLD>
__global__ void __launch_bounds__(512)
dca21_tensor_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                    const float* __restrict__ V, float* __restrict__ out,
                    int N, float scale, float gamma, float log2gamma) {
    extern __shared__ float smem[];
    float* sQ  = smem;                          // [64][64] query rows
    float* sKV = sQ + DCA21_QROWS * DCA21_D;    // [64][64] K tile, then V^T
    float* sSc = sKV + DCA21_KTILE * DCA21_D;   // [64][64] decayed scores

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * DCA21_QROWS;
    const int wt = warp >> 2;                   // 16-row A tile 0..3
    const int kr = warp & 3;                    // key/dim role 0..3

    // ---- stage Q rows (zeros out of range)
    for (int idx = tid; idx < DCA21_QROWS * DCA21_D; idx += 512) {
        int r = idx / DCA21_D, c = idx % DCA21_D;
        int gi = row0 + r;
        float v = 0.f;
        if (gi < N) v = Q[(size_t)gi * DCA21_D + c];
        sQ[r * DCA21_D + c] = v;
    }
    // FOLD: per-lane-constant B factors for this lane's K-fragment rows
    // (keys kr*16+g and kr*16+8+g — nh=0/1 of the QK phase).
    float bf0 = 0.f, bf1 = 0.f;
    if (FOLD) {
        bf0 = dca21_ex2((float)(63 - (kr * 16 + g)) * log2gamma);
        bf1 = dca21_ex2((float)(63 - (kr * 16 + 8 + g)) * log2gamma);
    }
    __syncthreads();

    // PV register accumulators (6-call split: main + 5 corrections): warp
    // (wt, kr) covers rows [wt*16, +16) x dims [kr*16, +16). All 64 keys
    // of each k-tile accumulate HERE, in one warp's registers.
    float pvc[6][2][4];
    #pragma unroll
    for (int c = 0; c < 6; c++)
        #pragma unroll
        for (int f = 0; f < 2; f++)
            #pragma unroll
            for (int e = 0; e < 4; e++) pvc[c][f][e] = 0.f;

    // CAUSAL walk: the block's causal key union = [0, m_hi] (block-wide
    // bound — per-warp bounds leave smem rows unstaged, the family
    // lesson). Tiles fully past the diagonal are never visited.
    const int m_hi = min(N - 1, row0 + DCA21_QROWS - 1);
    for (int k0 = 0; k0 <= m_hi; k0 += DCA21_KTILE) {
        const int tn = min(DCA21_KTILE, m_hi - k0 + 1);
        // ---- stage K tile (rows = keys; zeros past the causal bound)
        for (int idx = tid; idx < DCA21_KTILE * DCA21_D; idx += 512) {
            int r = idx / DCA21_D, c = idx % DCA21_D;
            int pos = k0 + r;
            float v = 0.f;
            if (r < tn) v = K[(size_t)pos * DCA21_D + c];
            sKV[r * DCA21_D + c] = v;
        }
        __syncthreads();

        // ---- QK phase: warp (wt, kr) covers rows [wt*16, +16) x keys
        // [kr*16, +16) — 2 n-windows of 8 keys each, 8 k-steps of 8 dims.
        // A reg r -> (row = g + 8*(r&1), k = t + 4*(r>>1)); B row = key.
        // FOLD: A[row] = gamma^(row0+row-k0-63) multiplies the A fragment
        // (2 ex2 per lane per tile, hoisted out of the k-walk); B[key]
        // is the per-lane-constant bf pair. The mma then produces
        // already-decayed raw scores; the epilogue applies only the
        // causal mask + scale.
        {
            float af0 = 0.f, af1 = 0.f;
            if (FOLD) {
                af0 = dca21_ex2((float)(row0 + wt * 16 + g - k0 - 63) * log2gamma);
                af1 = dca21_ex2((float)(row0 + wt * 16 + g + 8 - k0 - 63) * log2gamma);
            }
            float cq[6][2][4];
            #pragma unroll
            for (int c = 0; c < 6; c++)
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int e = 0; e < 4; e++) cq[c][nh][e] = 0.f;
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4], b_raw[2][2];
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    a_raw[r] = sQ[(wt * 16 + g + 8 * (r & 1)) * DCA21_D +
                                  ks * 8 + t + 4 * (r >> 1)];
                    if (FOLD) a_raw[r] *= (r & 1) ? af1 : af0;
                }
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    b_raw[nh][0] = sKV[(kr * 16 + nh * 8 + g) * DCA21_D + ks * 8 + t];
                    b_raw[nh][1] = sKV[(kr * 16 + nh * 8 + g) * DCA21_D + ks * 8 + t + 4];
                    if (FOLD) {
                        b_raw[nh][0] *= (nh ? bf1 : bf0);
                        b_raw[nh][1] *= (nh ? bf1 : bf0);
                    }
                }
                float ah[4], al[4], alh[4], all_[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    ah[e] = dca21_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e];
                    alh[e] = dca21_to_tf32(al[e]); all_[e] = al[e] - alh[e];
                }
                float bh[2][2], bl[2][2], blh[2][2], bll[2][2];
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        bh[nh][e] = dca21_to_tf32(b_raw[nh][e]);
                        bl[nh][e] = b_raw[nh][e] - bh[nh][e];
                        blh[nh][e] = dca21_to_tf32(bl[nh][e]);
                        bll[nh][e] = bl[nh][e] - blh[nh][e];
                    }
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    dca21_mma_tf32(cq[0][nh], ah, bh[nh], cq[0][nh]);
                    dca21_mma_tf32(cq[1][nh], ah, bl[nh], cq[1][nh]);
                    dca21_mma_tf32(cq[2][nh], al, bh[nh], cq[2][nh]);
                    dca21_mma_tf32(cq[3][nh], alh, blh[nh], cq[3][nh]);
                    dca21_mma_tf32(cq[4][nh], alh, bll[nh], cq[4][nh]);
                    dca21_mma_tf32(cq[5][nh], all_, blh[nh], cq[5][nh]);
                }
            }
            // epilogue: causal mask (pos <= gi, else 0) + scale. The
            // non-fold path applies the per-cell decay here instead.
            #pragma unroll
            for (int nh = 0; nh < 2; nh++) {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    int row = wt * 16 + g + 8 * (e >> 1);
                    int kcol = kr * 16 + nh * 8 + 2 * t + (e & 1);
                    int gi = row0 + row;
                    int pos = k0 + kcol;
                    float v = 0.f;
                    if (pos <= gi && gi < N) {
                        v = (cq[0][nh][e] + cq[1][nh][e] + cq[2][nh][e] +
                             cq[3][nh][e] + cq[4][nh][e] + cq[5][nh][e]) * scale;
                        if (!FOLD)
                            v *= dca21_ex2((float)(gi - pos) * log2gamma);
                    }
                    sSc[row * DCA21_KTILE + kcol] = v;
                }
            }
        }
        __syncthreads();

        // ---- stage V^T into the shared K/V buffer ([dim][krow])
        {
            for (int idx = tid; idx < DCA21_KTILE * DCA21_D; idx += 512) {
                int r = idx / DCA21_D, c = idx % DCA21_D;   // r = key row, c = dim
                int pos = k0 + r;
                float v = 0.f;
                if (r < tn) v = V[(size_t)pos * DCA21_D + c];
                sKV[c * DCA21_KTILE + r] = v;
            }
        }
        __syncthreads();
        {
            // PV: A = decayed scores (rows [wt*16,+16) x ALL 64 keys),
            // B = V^T (dims [kr*16,+16) x 64 keys). 8 k-steps of 8 keys.
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4];
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    a_raw[r] = sSc[(wt * 16 + g + 8 * (r & 1)) * DCA21_KTILE +
                                   ks * 8 + t + 4 * (r >> 1)];
                float ah[4], al[4], alh[4], all_[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    ah[e] = dca21_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e];
                    alh[e] = dca21_to_tf32(al[e]); all_[e] = al[e] - alh[e];
                }
                #pragma unroll
                for (int df = 0; df < 2; df++) {
                    int dim = kr * 16 + df * 8 + g;
                    float b_raw[2];
                    b_raw[0] = sKV[dim * DCA21_KTILE + ks * 8 + t];
                    b_raw[1] = sKV[dim * DCA21_KTILE + ks * 8 + t + 4];
                    float bh[2], bl[2], blh[2], bll[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        bh[e] = dca21_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e];
                        blh[e] = dca21_to_tf32(bl[e]); bll[e] = bl[e] - blh[e];
                    }
                    dca21_mma_tf32(pvc[0][df], ah, bh, pvc[0][df]);
                    dca21_mma_tf32(pvc[1][df], ah, bl, pvc[1][df]);
                    dca21_mma_tf32(pvc[2][df], al, bh, pvc[2][df]);
                    dca21_mma_tf32(pvc[3][df], alh, blh, pvc[3][df]);
                    dca21_mma_tf32(pvc[4][df], alh, bll, pvc[4][df]);
                    dca21_mma_tf32(pvc[5][df], all_, blh, pvc[5][df]);
                }
            }
        }
        __syncthreads();
    }

    // ---- merge the 6 split accumulators, store O. Lane (g,t) reg e
    // holds cell (row = wt*16 + g + 8*(e>>1), dim = kr*16 + df*8 + 2t + (e&1)).
    #pragma unroll
    for (int df = 0; df < 2; df++) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int row = wt * 16 + g + 8 * (e >> 1);
            int dim = kr * 16 + df * 8 + 2 * t + (e & 1);
            int gi = row0 + row;
            if (gi < N) {
                float acc = pvc[0][df][e] + pvc[1][df][e] + pvc[2][df][e] +
                            pvc[3][df][e] + pvc[4][df][e] + pvc[5][df][e];
                out[(size_t)gi * DCA21_D + dim] = acc;
            }
        }
    }
}

// smem (floats): sQ 64*64 + sKV 64*64 + sSc 64*64 = 12288 floats =
// 49,152 B. Attribute set PER CALL (the MLA probe lesson).
static void dca21_tensor_launch(const float* Q, const float* K, const float* V,
                               float* out, int N, float gamma) {
    const size_t smem_bytes = (size_t)(DCA21_QROWS * DCA21_D +
                                      DCA21_KTILE * DCA21_D +
                                      DCA21_QROWS * DCA21_KTILE) * 4;
    float scale = 1.0f / sqrtf((float)DCA21_D);
    float log2gamma = log2f(gamma);
    dim3 grid((N + DCA21_QROWS - 1) / DCA21_QROWS);
    if (gamma >= 0.75f) {
        cudaFuncSetAttribute(dca21_tensor_kernel<1>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        dca21_tensor_kernel<1><<<grid, 512, smem_bytes>>>(Q, K, V, out, N, scale,
                                                          gamma, log2gamma);
    } else {
        cudaFuncSetAttribute(dca21_tensor_kernel<0>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        dca21_tensor_kernel<0><<<grid, 512, smem_bytes>>>(Q, K, V, out, N, scale,
                                                          gamma, log2gamma);
    }
}

// sm_121 dispatch: tensor path for D == 64 (the perf shape's width); the
// CUDA-core path (fused regblock / two-kernel fallback) for every other
// shape — renamed dca_cuda_core_solve in solution_common.cuh.
extern "C" void solve(const float* Q, const float* K, const float* V,
                      float* output, int seq_len, int d_model, float gamma) {
    if (d_model == DCA21_D) {
        dca21_tensor_launch(Q, K, V, output, seq_len, gamma);
        cudaDeviceSynchronize();
        return;
    }
    dca_cuda_core_solve(Q, K, V, output, seq_len, d_model, gamma);
}
