// =====================================================================================
// softcapped-sliding-window-attention (LeetGPU #152, hard) — GB10 (sm_121)
// variant.
//
// ROUND-21 TENSOR PATH — 3xTF32 mma.sync m16n8k8 fused flash, mirroring the
// speculative-tree-attention geometry (fragment layouts re-validated on this
// hardware by /tmp/sw21/geom_probe.cu and geom_pv7.cu). The two GEMMs of the
// flash loop (QK^T and W·V) are tensor-core work the shipped CUDA-core kernel
// executes at 0.51 TF; the tanh softcap and the sliding-window mask stay
// elementwise fp32 in the softmax pass.
//
// Block geometry: one block per (64 query rows, query head), 16 warps/512
// threads, grid (ceil(S/64), Hq). smem = sQ[64][64] + sKV[64][64] (K tile,
// then V^T restaged into the same storage) + sSc[64][64] (raw scores ->
// exp weights in place) + 3x64 softmax state = 49,664 B (needs the >48 KB
// opt-in; under the GB10's 99 KB cap).
//
// Key walk: the 64 rows' windows span the union [row0-w+1, row0+63] — tiles
// of 64 keys walk that union (17 tiles at the perf shape). Per tile:
//   QK phase: warp (wt = w>>2, kr = w&3) computes scores for rows
//   [wt*16, +16) x keys [kr*16, +16) — 2 n-fragments x 8 k-steps x 3
//   (3xTF32) = 48 mma. The 4x4 warp grid covers the 64x64 score tile once.
//   Window/causal mask applied in the store epilogue (-inf outside
//   [max(0,row-w+1), row]).
//   Softmax pass: thread-per-row over the full 64-key row of sSc: cap each
//   score (s = cap*tanh(raw*scale/cap) — scale BEFORE the cap, monotone so
//   the max pass runs on capped values), online update m/L, weights overwrite
//   sSc with exp(s - mn) (0 for masked).
//   PV phase: sKV restaged as V^T (dim-major, key-fast); warp (wt, dr = w&3)
//   accumulates rows [wt*16, +16) x dims [dr*16, +16) over ALL 64 keys —
//   2 n-fragments x 8 k-steps x 3 = 48 mma, accumulators never split across
//   warps. Accumulator rescale by the per-row softmax ratio happens before the
//   mma loop (each warp's 16 rows read their own rs from smem state).
//
// ACCURACY (tolerance gate): harness bar 1e-5 + 1e-5|ref| against a double
// reference. Host probe (/tmp/sw21/probe_tol.cpp) at the harness's input
// scales: plain tf32 QK leaves worst final-output error 2.0-2.3e-4 — 20x
// over the bar. 3xTF32 split-precision measures 2.9e-8 (perf shape) /
// 5.0e-8 (small-cap saturation case), 200x under the bar. PV uses the same
// 3x split on (weights, V).
//
// GATE: d == 64 only (the perf shape's head width; other widths keep the
// CUDA-core kernels). The CUDA-core fallback in solution_common.cuh handles
// every other shape on every arch.
// =====================================================================================
#include "solution_common.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#define SW_QROWS 64
#define SW_KTILE 64
#define SW_D 64

__device__ __forceinline__ float sw_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void sw_mma_tf32(float* d, const float* a, const float* b,
                                           const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// grid (ceil(S/64), Hq), 512 threads. Requires d == 64. Query rows >= S
// stage as zeros and never store (softmax state stays -inf/0); keys outside
// [max(0, row-w+1), row] mask to -inf (exp -> exactly 0 weight). Partial
// tiles at any S/w are therefore exact.
__global__ void __launch_bounds__(512)
sw_tensor_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                 const float* __restrict__ V, float* __restrict__ out,
                 int Hq, int Hkv, int S, int w, float cap, float scale) {
    extern __shared__ float smem[];
    float* sQ  = smem;                          // [64][64] query rows
    float* sKV = sQ + SW_QROWS * SW_D;          // [64][64] K tile, then V^T
    float* sSc = sKV + SW_KTILE * SW_D;         // [64][64] scores -> weights
    float* sM  = sSc + SW_QROWS * SW_KTILE;     // [64] running max
    float* sL  = sM + SW_QROWS;                 // [64] running sum
    float* sRs = sL + SW_QROWS;                 // [64] this-tile rescale

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int h = blockIdx.y;                    // query head
    const int grp = Hq / Hkv;
    const int g_head = h / grp;                  // KV head
    const int row0 = blockIdx.x * SW_QROWS;
    const int wt = warp >> 2;                    // 16-row group 0..3
    const int xr = warp & 3;                     // key/dim role 0..3

    // ---- stage Q rows (zeros out of range) + init softmax state
    for (int idx = tid; idx < SW_QROWS * SW_D; idx += 512) {
        int r = idx / SW_D, c = idx % SW_D;
        int gi = row0 + r;
        float v = 0.f;
        if (gi < S) v = Q[((size_t)h * S + gi) * SW_D + c];
        sQ[r * SW_D + c] = v;
    }
    for (int idx = tid; idx < SW_QROWS; idx += 512) {
        sM[idx] = -CUDART_INF_F;
        sL[idx] = 0.f;
    }
    __syncthreads();

    // PV register accumulators: warp (wt, dr) covers rows [wt*16, +16) x
    // dims [dr*16, +16) — 2 d-fragments of 8 x 3 (main + 2 corrections).
    // All 64 keys of each k-tile accumulate HERE, in one warp's registers.
    float pvm[2][4], pv1[2][4], pv2[2][4];
    #pragma unroll
    for (int f = 0; f < 2; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) { pvm[f][e] = 0.f; pv1[f][e] = 0.f; pv2[f][e] = 0.f; }

    // Key-tile walk over the union window of the block's 64 rows:
    // [max(0, row0-w+1), min(S-1, row0+63)] in SW_KTILE steps.
    const int walk_lo = max(0, row0 - w + 1);
    const int walk_hi = min(S - 1, row0 + SW_QROWS - 1);
    for (int k0 = walk_lo; k0 <= walk_hi; k0 += SW_KTILE) {
        const int tn = min(SW_KTILE, walk_hi - k0 + 1);
        // ---- stage K tile (rows = keys of KV head g_head)
        for (int idx = tid; idx < SW_KTILE * SW_D; idx += 512) {
            int r = idx / SW_D, c = idx % SW_D;
            int pos = k0 + r;
            float v = 0.f;
            if (r < tn && pos < S)
                v = K[((size_t)g_head * S + pos) * SW_D + c];
            sKV[r * SW_D + c] = v;
        }
        __syncthreads();

        // ---- QK phase: warp (wt, kr=xr) covers keys [xr*16, +16) for rows
        // [wt*16, +16) — TWO mma n-windows of 8 keys each.
        // A reg r -> (row = g + 8*(r&1), k = t + 4*(r>>1));
        // B row = key index; C reg e -> (row = g + 8*(e>>1),
        // key = xr*16 + nh*8 + 2t + (e&1)).
        {
            float cm[2][4], c1[2][4], c2[2][4];
            #pragma unroll
            for (int nh = 0; nh < 2; nh++)
                #pragma unroll
                for (int e = 0; e < 4; e++) { cm[nh][e] = 0.f; c1[nh][e] = 0.f; c2[nh][e] = 0.f; }
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4], b_raw[2][2];
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    a_raw[r] = sQ[(wt * 16 + g + 8 * (r & 1)) * SW_D +
                                  ks * 8 + t + 4 * (r >> 1)];
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    b_raw[nh][0] = sKV[(xr * 16 + nh * 8 + g) * SW_D + ks * 8 + t];
                    b_raw[nh][1] = sKV[(xr * 16 + nh * 8 + g) * SW_D + ks * 8 + t + 4];
                }
                float ah[4], al[4], bh[2][2], bl[2][2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = sw_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int e = 0; e < 2; e++) { bh[nh][e] = sw_to_tf32(b_raw[nh][e]); bl[nh][e] = b_raw[nh][e] - bh[nh][e]; }
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    sw_mma_tf32(cm[nh], ah, bh[nh], cm[nh]);
                    sw_mma_tf32(c1[nh], ah, bl[nh], c1[nh]);
                    sw_mma_tf32(c2[nh], al, bh[nh], c2[nh]);
                }
            }
            #pragma unroll
            for (int nh = 0; nh < 2; nh++) {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    int r = wt * 16 + g + 8 * (e >> 1);
                    int kc = xr * 16 + nh * 8 + 2 * t + (e & 1);
                    int gr = row0 + r;
                    int gk = k0 + kc;
                    // window mask: j <= i AND j >= i-w+1 (global indices)
                    bool allowed = (r < SW_QROWS) && (gk >= 0) && (gk <= gr) &&
                                  (gk >= gr - w + 1) && (gr < S);
                    float v = (cm[nh][e] + c1[nh][e] + c2[nh][e]) * scale;
                    sSc[r * SW_KTILE + kc] = allowed ? v : -CUDART_INF_F;
                }
            }
        }
        __syncthreads();

        // ---- softmax update: thread per row over the full 64-key tile.
        // Softcap FIRST (monotone, so the max runs on capped values):
        // s = cap*tanh(raw/cap); raw already carries 1/sqrt(d).
        // mn = max(m, max_k s); rs = exp(m - mn); L = L*rs + sum exp(s-mn);
        // weights overwrite scores in place (exp(s - mn), 0 for masked).
        for (int rr = tid; rr < SW_QROWS; rr += 512) {
            int gr = row0 + rr;
            if (gr >= S) continue;
            float* sc = sSc + rr * SW_KTILE;
            float m0 = sM[rr];
            float mx = m0;
            for (int kk = 0; kk < SW_KTILE; kk++) {
                float s = (sc[kk] == -CUDART_INF_F) ? -CUDART_INF_F
                                                    : cap * tanhf(sc[kk] / cap);
                sc[kk] = s;
                mx = fmaxf(mx, s);
            }
            float sum = 0.f;
            for (int kk = 0; kk < SW_KTILE; kk++) {
                float e = (sc[kk] == -CUDART_INF_F) ? 0.f : __expf(sc[kk] - mx);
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
        // restage V^T into the shared K/V buffer and accumulate this tile.
        {
            float rs0 = sRs[wt * 16 + g];
            float rs1 = sRs[wt * 16 + g + 8];
            #pragma unroll
            for (int f = 0; f < 2; f++) {
                pvm[f][0] *= rs0; pvm[f][1] *= rs0; pvm[f][2] *= rs1; pvm[f][3] *= rs1;
                pv1[f][0] *= rs0; pv1[f][1] *= rs0; pv1[f][2] *= rs1; pv1[f][3] *= rs1;
                pv2[f][0] *= rs0; pv2[f][1] *= rs0; pv2[f][2] *= rs1; pv2[f][3] *= rs1;
            }
        }
        __syncthreads();                        // K tile consumed; reuse buffer
        {
            // V^T: [dim][krow] so the mma B-fragment reads k from the fast
            // index (geom_pv7-validated layout)
            for (int idx = tid; idx < SW_KTILE * SW_D; idx += 512) {
                int r = idx / SW_D, c = idx % SW_D;   // r = key row, c = dim
                int pos = k0 + r;
                float v = 0.f;
                if (r < tn && pos < S)
                    v = V[((size_t)g_head * S + pos) * SW_D + c];
                sKV[c * SW_KTILE + r] = v;
            }
        }
        __syncthreads();
        {
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4];
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    a_raw[r] = sSc[(wt * 16 + g + 8 * (r & 1)) * SW_KTILE +
                                   ks * 8 + t + 4 * (r >> 1)];
                float ah[4], al[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = sw_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int df = 0; df < 2; df++) {
                    int dim = xr * 16 + df * 8 + g;
                    float b_raw[2];
                    b_raw[0] = sKV[dim * SW_KTILE + ks * 8 + t];
                    b_raw[1] = sKV[dim * SW_KTILE + ks * 8 + t + 4];
                    float bh[2], bl[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) { bh[e] = sw_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                    sw_mma_tf32(pvm[df], ah, bh, pvm[df]);
                    sw_mma_tf32(pv1[df], ah, bl, pv1[df]);
                    sw_mma_tf32(pv2[df], al, bh, pv2[df]);
                }
            }
        }
        __syncthreads();
    }

    // ---- merge corrections, store O = acc / L. Lane (g,t) reg e holds cell
    // (row = wt*16 + g + 8*(e>>1), dim = xr*16 + df*8 + 2t + (e&1)).
    #pragma unroll
    for (int df = 0; df < 2; df++) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int r = wt * 16 + g + 8 * (e >> 1);
            int dim = xr * 16 + df * 8 + 2 * t + (e & 1);
            int gr = row0 + r;
            if (gr < S) {
                float L = sL[r];
                float acc = pvm[df][e] + pv1[df][e] + pv2[df][e];
                out[((size_t)h * S + gr) * SW_D + dim] = acc / L;
            }
        }
    }
}

// smem (floats): sQ 64*64 = 4096; sKV 64*64 = 4096 (K/V shared);
// sSc 64*64 = 4096; state 3*64 = 192 — total 12480 floats = 49,920 B
// (needs the >48KB opt-in; under the GB10's 99KB cap).
static bool sw_attr_done = false;
static void sw_tensor_launch(const float* Q, const float* K, const float* V,
                            float* out, int Hq, int Hkv, int S, int w,
                            float cap, float scale) {
    const size_t smem_bytes = (size_t)(SW_QROWS * SW_D + SW_KTILE * SW_D +
                                      SW_QROWS * SW_KTILE + 3 * SW_QROWS) * 4;
    if (!sw_attr_done) {
        cudaFuncSetAttribute(sw_tensor_kernel,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        sw_attr_done = true;
    }
    dim3 grid((S + SW_QROWS - 1) / SW_QROWS, Hq);
    sw_tensor_kernel<<<grid, 512, smem_bytes>>>(Q, K, V, out, Hq, Hkv, S, w,
                                               cap, scale);
}

// sm_121 dispatch: 3xTF32 tensor flash for d == 64 (the perf shape's head
// width); the shipped CUDA-core kernels for everything else (other head
// widths, any group).
extern "C" void solve(const float* Q, const float* K, const float* V,
                      float* output, int num_q_heads, int num_kv_heads,
                      int seq_len, int head_dim, int window_size,
                      float softcap) {
    float scale = rsqrtf((float)head_dim);
    if (head_dim == SW_D) {
        sw_tensor_launch(Q, K, V, output, num_q_heads, num_kv_heads, seq_len,
                         window_size, softcap, scale);
        cudaDeviceSynchronize();
        return;
    }
    sw_cuda_core_solve(Q, K, V, output, num_q_heads, num_kv_heads, seq_len,
                       head_dim, window_size, softcap, scale);
}
