// =====================================================================================
// dit-block (LeetGPU #116, hard) — GB10 (sm_121) variant.
// adaLN-Zero DiT block: d_model=512, 8 heads x dk=64 (non-causal), MLP 2048,
// LN eps 1e-6 no affine, modulation scales (1+alpha), GELU-tanh. Perf shape
// B=4, T=1024 (~34 GFLOP).
//
// ROUND-18 TENSOR PATH — 3xTF32 mma.sync m16n8k8 fused flash for the
// attention stage, gated to T % 32 == 0 && T >= 32: one block covers 32
// query rows x 2 heads (grid.x = B*T/32, grid.y = 4) as two 16-row A
// tiles, K/V tiles staged ONCE per block for both tiles (KV traffic halved
// vs 16-row blocks — measured 4.51 -> 2.50 ms flash-only). Because T is a
// multiple of 32, a 32-row block never crosses a sample boundary: every
// row of the block belongs to the same batch sample (tokens never mix
// across samples). Warp decode: tile = warp>>3, lh = (warp>>2)&1 (local
// head), role = warp&3 (QK key chunk / PV dim eighth); every (tile, lh,
// role) assignment is held by exactly one warp and the QK/PV coverage is
// complete with no duplicate work. Out-of-range rows stage as zeros;
// out-of-range keys mask to -inf (exp -> 0), so partial tiles are exact.
//
// ACCURACY (tolerance gate): the harness checks 2e-3 + 2e-3*|ref| against
// a CPU double reference (5 cases incl. the perf shape). Plain tf32 QK
// products measure ~1.1e-2 worst raw score error at dk=64 on N(0,1)
// inputs (/tmp/dit18/probe_qk.cu) — ~5x the bar before softmax; the LN
// chain upstream amplifies, not divides. 3xTF32 split-precision (hi =
// tf32(x), lo = x - hi; C = Ah*Bh + Ah*Bl + Al*Bh, the
// matrix-multiplication T52 scheme, corrections merged once per k-tile)
// measures 4.8e-6 worst raw score error, and the full fused kernel
// measures 0/2048 sampled cells outside the bar at B=4/T=1024 and
// 0/2048 at the edge shapes B=2/T=64, B=3/T=32, B=1/T=32, B=2/T=96,
// B=4/T=512 (/tmp/dit18/dit_tensor_flash32.cu). PV uses the same 3xTF32
// split on (weights, V).
//
// Everything else — the adaLN prologue, LN+modulate, the A*B^T regblock
// GEMMs (QKV, W_o, fc1+GELU, fc2), the fused-launch CUDA-core flash for
// T % 32 != 0, and the gated residuals — stays in solution_common.cuh
// (dit_cuda_core_solve). sm_90/sm_100 keep the CUDA-core kernels entirely
// (mma.sync tf32 PTX is ptxas-rejected on sm_90; no H100/B200 on this
// box).
// =====================================================================================
#include "solution_common.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#define DT_HTILE 2
#define DT_QROWS 32
#define DT_KTILE 32
#define DT_D 64

__device__ __forceinline__ float dt_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void dt_mma_tf32(float* d, const float* a, const float* b,
                                           const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// grid (R/32, 4), 512 threads. R = B*T; requires T % 32 == 0 && T >= 32.
// QKV layout: (B*T, 1536) — Q at col 0, K at 512, V at 1024, head h cols
// h*64. Output O: (B*T, 512), head h cols h*64. The block's 32 rows all
// belong to sample b = row0/T (T % 32 == 0 keeps blocks inside samples).
__global__ void __launch_bounds__(512)
dit_tensor_flash(const float* __restrict__ QKV, float* __restrict__ O,
                 int T, int R, float scale) {
    extern __shared__ float smem[];
    // sQh: [2][32][64]  q rows for the 2 heads of this block
    // sKh: [2][32][64]  K tiles for the 2 heads (staged block-uniformly —
    //                   a per-warp head decode would race different heads'
    //                   data into one buffer; the dit18 probe caught this)
    // sVt: [2][64][32]  V tiles transposed ([dim][krow]) for the 2 heads
    // sSc: [2][32][32]  score tile; sW: exp weights
    // sM/sL/sRs: [2][32] running softmax state
    float* sQh = smem;
    float* sKh = sQh + DT_HTILE * DT_QROWS * DT_D;
    float* sVt = sKh + DT_HTILE * DT_KTILE * DT_D;
    float* sSc = sVt + DT_HTILE * DT_D * DT_KTILE;
    float* sW  = sSc + DT_HTILE * DT_QROWS * DT_KTILE;
    float* sM  = sW + DT_HTILE * DT_QROWS * DT_KTILE;
    float* sL  = sM + DT_HTILE * DT_QROWS;
    float* sRs = sL + DT_HTILE * DT_QROWS;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * DT_QROWS;
    const int tile = warp >> 3;               // 16-row half of the 32-row block
    const int lh = (warp >> 2) & 1;           // local head 0/1
    const int role = warp & 3;                // QK key chunk / PV dim eighth
    const int head = blockIdx.y * DT_HTILE + lh;

    const int b = row0 / T;                   // block-uniform sample index
    const size_t sample_base = (size_t)b * T;

    // ---- stage Q rows for the 2 heads (zeros out of range)
    for (int idx = tid; idx < DT_HTILE * DT_QROWS * DT_D; idx += 512) {
        int hh = idx / (DT_QROWS * DT_D);
        int rem = idx % (DT_QROWS * DT_D);
        int r = rem / DT_D, c = rem % DT_D;
        int gi = row0 + r;
        float v = 0.f;
        if (gi < R)
            v = QKV[(size_t)gi * 1536 + (blockIdx.y * DT_HTILE + hh) * 64 + c];
        sQh[(hh * DT_QROWS + r) * DT_D + c] = v;
    }
    for (int idx = tid; idx < DT_HTILE * DT_QROWS; idx += 512) {
        sM[idx] = -CUDART_INF_F;
        sL[idx] = 0.f;
    }
    __syncthreads();

    // PV register accumulators: warp (tile, lh, role) covers dims
    // [role*16, +16) for its tile's 16 rows — 2 df chunks of 8 -> 2 mma
    // chains x 3 (main + corrections). All 32 keys of each k-tile
    // accumulate HERE, in one warp's registers — never split across warps.
    float pvm[2][4], pv1[2][4], pv2[2][4];
    #pragma unroll
    for (int f = 0; f < 2; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) { pvm[f][e] = 0.f; pv1[f][e] = 0.f; pv2[f][e] = 0.f; }

    for (int k0 = 0; k0 < T; k0 += DT_KTILE) {
        const int tn = min(DT_KTILE, T - k0);
        // ---- stage K/V tiles for BOTH local heads (uniform hh decode)
        for (int idx = tid; idx < DT_HTILE * DT_KTILE * DT_D; idx += 512) {
            int hh = idx / (DT_KTILE * DT_D);
            int rem = idx % (DT_KTILE * DT_D);
            int r = rem / DT_D, c = rem % DT_D;
            int pos = k0 + r;
            int gh = blockIdx.y * DT_HTILE + hh;
            float kv = 0.f, vv = 0.f;
            if (r < tn) {
                size_t off = (sample_base + pos) * 1536;
                kv = QKV[off + 512 + gh * 64 + c];
                vv = QKV[off + 1024 + gh * 64 + c];
            }
            sKh[(hh * DT_KTILE + r) * DT_D + c] = kv;
            sVt[(hh * DT_D + c) * DT_KTILE + r] = vv;
        }
        __syncthreads();

        // ---- QK phase: warp (tile, lh, role) covers krows [role*8, +8);
        // the 4 roles tile the 32-key chunk for this tile's 16 rows.
        {
            const int krow = role * 8 + g;
            float cm[4] = {0,0,0,0}, c1[4] = {0,0,0,0}, c2[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4], b_raw[2];
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    // fragment layout (maptest-validated): reg r holds cell
                    // (row = g + 8*(r&1), k = t + 4*(r>>1))
                    int row = tile * 16 + g + 8 * (r & 1);
                    a_raw[r] = sQh[(lh * DT_QROWS + row) * DT_D + ks * 8 + t + 4 * (r >> 1)];
                }
                b_raw[0] = sKh[(lh * DT_KTILE + krow) * DT_D + ks * 8 + t];
                b_raw[1] = sKh[(lh * DT_KTILE + krow) * DT_D + ks * 8 + t + 4];
                float ah[4], al[4], bh[2], bl[2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = dt_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int e = 0; e < 2; e++) { bh[e] = dt_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                dt_mma_tf32(cm, ah, bh, cm);
                dt_mma_tf32(c1, ah, bl, c1);
                dt_mma_tf32(c2, al, bh, c2);
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int row = tile * 16 + g + 8 * (e >> 1);
                int kcol = role * 8 + 2 * t + (e & 1);
                float v = (cm[e] + c1[e] + c2[e]) * scale;
                sSc[(lh * DT_QROWS + row) * DT_KTILE + kcol] =
                    (k0 + kcol < T) ? v : -CUDART_INF_F;
            }
        }
        __syncthreads();

        // ---- softmax update (threads 0..63; thread per (head,row) does the
        // full 32-col row): mn = max(m, max_k s); rs = exp(m - mn);
        // L = L*rs + sum_k exp(s_k - mn); weights w_k stored for PV.
        for (int hr = tid; hr < DT_HTILE * DT_QROWS; hr += 512) {
            int hh = hr / DT_QROWS, r = hr % DT_QROWS;
            int gi = row0 + r;
            if (gi >= R) continue;
            const float* sc = sSc + (hh * DT_QROWS + r) * DT_KTILE;
            float m0 = sM[hr];
            float mx = m0;
            for (int kk = 0; kk < DT_KTILE; kk++) mx = fmaxf(mx, sc[kk]);
            float* w = sW + (hh * DT_QROWS + r) * DT_KTILE;
            float sum = 0.f;
            for (int kk = 0; kk < DT_KTILE; kk++) {
                float e = __expf(sc[kk] - mx);
                w[kk] = e;
                sum += e;
            }
            float rs = (m0 == -CUDART_INF_F) ? 0.f : __expf(m0 - mx);
            sM[hr] = mx;
            sL[hr] = sL[hr] * rs + sum;
            sRs[hr] = rs;
        }
        __syncthreads();

        // ---- rescale PV accumulators by sRs[head][tile-row] for the rows
        // this lane holds (rows g and g+8 of the tile), then accumulate
        // this tile's PV. The correction accumulators merge ONCE per k-tile
        // (the T52 trap).
        {
            float rs0 = sRs[lh * DT_QROWS + tile * 16 + g];
            float rs1 = sRs[lh * DT_QROWS + tile * 16 + g + 8];
            #pragma unroll
            for (int f = 0; f < 2; f++) {
                pvm[f][0] *= rs0; pvm[f][1] *= rs0; pvm[f][2] *= rs1; pvm[f][3] *= rs1;
                pv1[f][0] *= rs0; pv1[f][1] *= rs0; pv1[f][2] *= rs1; pv1[f][3] *= rs1;
                pv2[f][0] *= rs0; pv2[f][1] *= rs0; pv2[f][2] *= rs1; pv2[f][3] *= rs1;
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                float a_raw[4];
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    int row = tile * 16 + g + 8 * (r & 1);
                    a_raw[r] = sW[(lh * DT_QROWS + row) * DT_KTILE + ks * 8 + t + 4 * (r >> 1)];
                }
                float ah[4], al[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = dt_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int df = 0; df < 2; df++) {
                    int dim = role * 16 + df * 8 + g;
                    float b_raw[2];
                    // V is staged transposed ([dim][krow]); the hardware
                    // takes k from the fast index — dbg13-validated
                    b_raw[0] = sVt[(lh * DT_D + dim) * DT_KTILE + ks * 8 + t];
                    b_raw[1] = sVt[(lh * DT_D + dim) * DT_KTILE + ks * 8 + t + 4];
                    float bh[2], bl[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) { bh[e] = dt_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                    dt_mma_tf32(pvm[df], ah, bh, pvm[df]);
                    dt_mma_tf32(pv1[df], ah, bl, pv1[df]);
                    dt_mma_tf32(pv2[df], al, bh, pv2[df]);
                }
            }
        }
        __syncthreads();
    }

    // ---- merge corrections and store O = acc / L. Lane (g,t) e holds cell
    // (row = tile*16 + g + 8*(e>>1), dim = role*16 + df*8 + 2t + (e&1)).
    {
        #pragma unroll
        for (int df = 0; df < 2; df++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int row = tile * 16 + g + 8 * (e >> 1);
                int dim = role * 16 + df * 8 + 2 * t + (e & 1);
                int gi = row0 + row;
                if (gi < R) {
                    float L = sL[lh * DT_QROWS + row];
                    float acc = pvm[df][e] + pv1[df][e] + pv2[df][e];
                    O[(size_t)gi * 512 + head * 64 + dim] = acc / L;
                }
            }
        }
    }
}

// smem (floats): sQh 2*32*64 = 4096; sKh/sVt 2*2048 each = 8192; sSc/sW
// 2*1024 each = 4096; state 3*2*32 = 192 — total 16576 floats = 66,304 B
// (needs the >48KB opt-in; under the GB10's 99KB cap).
static bool dt_attr_done = false;
static void dit_tensor_flash_launch(const float* qkv, float* attn,
                                   int B, int T, float scale) {
    const int R = B * T;
    const size_t smem_bytes = (size_t)(DT_HTILE * DT_QROWS * DT_D +
                                      2 * DT_HTILE * DT_KTILE * DT_D +
                                      2 * DT_HTILE * DT_QROWS * DT_KTILE +
                                      3 * DT_HTILE * DT_QROWS) * 4;
    if (!dt_attr_done) {
        cudaFuncSetAttribute(dit_tensor_flash,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        dt_attr_done = true;
    }
    dim3 grid((R + DT_QROWS - 1) / DT_QROWS, 8 / DT_HTILE);
    dit_tensor_flash<<<grid, 512, smem_bytes>>>(qkv, attn, T, R, scale);
    cudaDeviceSynchronize();
}

// sm_121 dispatch: 3xTF32 tensor flash for the gated shapes (T % 32 == 0 &&
// T >= 32 keeps every 32-row block inside one batch sample), shipped
// CUDA-core flash for everything else; all other stages delegate to
// dit_cuda_core_solve unchanged.
extern "C" void solve(const float* x, const float* c, const float* weights,
                      float* output, int batch_size, int seq_len) {
    const int T = seq_len;
    if (T >= DT_QROWS && T % DT_QROWS == 0) {
        dit_cuda_core_solve(x, c, weights, output, batch_size, seq_len,
                            dit_tensor_flash_launch);
        return;
    }
    dit_cuda_core_solve(x, c, weights, output, batch_size, seq_len,
                        nullptr);
}
