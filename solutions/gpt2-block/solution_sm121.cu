// =====================================================================================
// gpt2-block (LeetGPU #74, hard) — GB10 (sm_121) variant.
// GPT-2 124M decoder block: d_model=768, 12 heads x dk=64 (non-causal),
// ffn=3072, GELU-tanh. Perf shape T=1024 (~17.7 GFLOP: 13.2 GEMM + 3.2
// attention + LN/adds).
//
// ROUND-18 TENSOR PATH — 3xTF32 mma.sync m16n8k8 fused flash for the
// attention stage, gated to T >= 32 (exact at EVERY shape: out-of-range
// query rows stage as zeros, out-of-range keys mask to -inf so exp() -> 0
// — partial tiles are provably exact, no T%32 gate needed). One block
// covers 32 query rows x 2 heads (grid.x = T/32, grid.y = 6) as two
// 16-row A tiles, K/V tiles staged ONCE per block for both tiles (KV
// traffic halved vs 16-row blocks). Warp decode: tile = warp>>3, lh =
// (warp>>2)&1 (local head), role = warp&3 (QK key chunk / PV dim
// eighth); every (tile, lh, role) assignment is held by exactly one warp
// and the QK/PV coverage is complete with no duplicate work.
//
// Why the attention stage only: fresh per-stage timing of the shipped
// pipeline (best-of-5, /tmp/gpt18/probe_stage.cu) puts the 12-head
// CUDA-core flash at 4.691 ms of the 9.341 ms total — the four regblock
// GEMMs together are only 2.29 ms (0.559 + 0.195 + 0.756 + 0.781) and
// the gated-attention round already adjudicated a 128x64 tensor GEMM at
// these exact shapes as NO-GO (the regblock is already at 8.4 TFLOPS
// there; a tensor rewrite bounds under 3% of this problem's total).
//
// ACCURACY (tolerance gate): the harness checks 2e-3 + 2e-3*|ref| against
// a CPU double reference (5 cases: T=4/1/64/256/1024). Plain tf32 QK
// products fail that bar outright (probe on all four GEMM shapes:
// 6.3e-3..1.2e-2 worst error = 3.2-6.1x the bar), and the QKV GEMM
// error would feed the softmax upstream of this kernel. 3xTF32
// split-precision (hi = tf32(x), lo = x - hi; C = Ah*Bh + Ah*Bl + Al*Bh,
// the matrix-multiplication T52 scheme, corrections merged once per
// k-tile) measures 0/3072 sampled cells outside the bar at T=1024 and
// at every probed edge shape T=31/32/33/40/63/64/96/128/256/511/512/
// 1023/2048/4096 — worst err/bar 0.0000 (/tmp/gpt18/probe_flash.cu).
// PV uses the same 3xTF32 split on (weights, V).
//
// Everything else — LN, the regblock GEMMs (QKV, attn-proj, fc+GELU,
// proj), and the residual adds — stays in solution_common.cuh
// (gpt2_cuda_core_solve). sm_90/sm_100 keep the CUDA-core kernels
// entirely (mma.sync tf32 PTX is ptxas-rejected on sm_90; no H100/B200
// on this box).
// =====================================================================================
#include "solution_common.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#define G2_QROWS 32
#define G2_HTILE 2
#define G2_KTILE 32
#define G2_D 64

__device__ __forceinline__ float g2_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void g2_mma_tf32(float* d, const float* a, const float* b,
                                           const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// grid (T/32, 6), 512 threads. QKV layout: (T, 2304) — Q at col 0, K at
// 768, V at 1536, head h at cols h*64 of each 768 slice. Output O:
// (T, 768), head h at cols h*64. Out-of-range query rows stage as zeros;
// out-of-range keys mask to -inf (exp -> 0), so partial tiles at any T
// are exact.
__global__ void __launch_bounds__(512)
g2_tensor_flash(const float* __restrict__ QKV, float* __restrict__ O,
                int T, float scale) {
    extern __shared__ float smem[];
    // sQh: [2][32][64]  q rows for the 2 heads of this block
    // sKh: [2][32][64]  K tiles for the 2 heads (staged block-uniformly —
    //                   a per-warp head decode would race different heads'
    //                   data into one buffer; the dit18 probe caught this)
    // sVt: [2][64][32]  V tiles transposed ([dim][krow]) for the 2 heads
    // sSc: [2][32][32]  score tile; sW: exp weights
    // sM/sL/sRs: [2][32] running softmax state
    float* sQh = smem;
    float* sKh = sQh + G2_HTILE * G2_QROWS * G2_D;
    float* sVt = sKh + G2_HTILE * G2_KTILE * G2_D;
    float* sSc = sVt + G2_HTILE * G2_D * G2_KTILE;
    float* sW  = sSc + G2_HTILE * G2_QROWS * G2_KTILE;
    float* sM  = sW + G2_HTILE * G2_QROWS * G2_KTILE;
    float* sL  = sM + G2_HTILE * G2_QROWS;
    float* sRs = sL + G2_HTILE * G2_QROWS;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * G2_QROWS;
    const int tile = warp >> 3;               // 16-row half of the 32-row block
    const int lh = (warp >> 2) & 1;           // local head 0/1
    const int role = warp & 3;                // QK key chunk / PV dim eighth
    const int head = blockIdx.y * G2_HTILE + lh;

    // ---- stage Q rows for the 2 heads (zeros out of range)
    for (int idx = tid; idx < G2_HTILE * G2_QROWS * G2_D; idx += 512) {
        int hh = idx / (G2_QROWS * G2_D);
        int rem = idx % (G2_QROWS * G2_D);
        int r = rem / G2_D, c = rem % G2_D;
        int gi = row0 + r;
        float v = 0.f;
        if (gi < T)
            v = QKV[(size_t)gi * 2304 + (blockIdx.y * G2_HTILE + hh) * 64 + c];
        sQh[(hh * G2_QROWS + r) * G2_D + c] = v;
    }
    for (int idx = tid; idx < G2_HTILE * G2_QROWS; idx += 512) {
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

    for (int k0 = 0; k0 < T; k0 += G2_KTILE) {
        const int tn = min(G2_KTILE, T - k0);
        // ---- stage K/V tiles for BOTH local heads (uniform hh decode)
        for (int idx = tid; idx < G2_HTILE * G2_KTILE * G2_D; idx += 512) {
            int hh = idx / (G2_KTILE * G2_D);
            int rem = idx % (G2_KTILE * G2_D);
            int r = rem / G2_D, c = rem % G2_D;
            int pos = k0 + r;
            int gh = blockIdx.y * G2_HTILE + hh;
            float kv = 0.f, vv = 0.f;
            if (r < tn) {
                size_t off = (size_t)pos * 2304;
                kv = QKV[off + 768 + gh * 64 + c];
                vv = QKV[off + 1536 + gh * 64 + c];
            }
            sKh[(hh * G2_KTILE + r) * G2_D + c] = kv;
            sVt[(hh * G2_D + c) * G2_KTILE + r] = vv;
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
                    a_raw[r] = sQh[(lh * G2_QROWS + row) * G2_D + ks * 8 + t + 4 * (r >> 1)];
                }
                b_raw[0] = sKh[(lh * G2_KTILE + krow) * G2_D + ks * 8 + t];
                b_raw[1] = sKh[(lh * G2_KTILE + krow) * G2_D + ks * 8 + t + 4];
                float ah[4], al[4], bh[2], bl[2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = g2_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int e = 0; e < 2; e++) { bh[e] = g2_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                g2_mma_tf32(cm, ah, bh, cm);
                g2_mma_tf32(c1, ah, bl, c1);
                g2_mma_tf32(c2, al, bh, c2);
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int row = tile * 16 + g + 8 * (e >> 1);
                int kcol = role * 8 + 2 * t + (e & 1);
                float v = (cm[e] + c1[e] + c2[e]) * scale;
                sSc[(lh * G2_QROWS + row) * G2_KTILE + kcol] =
                    (k0 + kcol < T) ? v : -CUDART_INF_F;
            }
        }
        __syncthreads();

        // ---- softmax update (threads 0..63; thread per (head,row) does the
        // full 32-col row): mn = max(m, max_k s); rs = exp(m - mn);
        // L = L*rs + sum_k exp(s_k - mn); weights w_k stored for PV.
        for (int hr = tid; hr < G2_HTILE * G2_QROWS; hr += 512) {
            int hh = hr / G2_QROWS, r = hr % G2_QROWS;
            int gi = row0 + r;
            if (gi >= T) continue;
            const float* sc = sSc + (hh * G2_QROWS + r) * G2_KTILE;
            float m0 = sM[hr];
            float mx = m0;
            for (int kk = 0; kk < G2_KTILE; kk++) mx = fmaxf(mx, sc[kk]);
            float* w = sW + (hh * G2_QROWS + r) * G2_KTILE;
            float sum = 0.f;
            for (int kk = 0; kk < G2_KTILE; kk++) {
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
            float rs0 = sRs[lh * G2_QROWS + tile * 16 + g];
            float rs1 = sRs[lh * G2_QROWS + tile * 16 + g + 8];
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
                    a_raw[r] = sW[(lh * G2_QROWS + row) * G2_KTILE + ks * 8 + t + 4 * (r >> 1)];
                }
                float ah[4], al[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = g2_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int df = 0; df < 2; df++) {
                    int dim = role * 16 + df * 8 + g;
                    float b_raw[2];
                    // V is staged transposed ([dim][krow]); the hardware
                    // takes k from the fast index — dbg13-validated
                    b_raw[0] = sVt[(lh * G2_D + dim) * G2_KTILE + ks * 8 + t];
                    b_raw[1] = sVt[(lh * G2_D + dim) * G2_KTILE + ks * 8 + t + 4];
                    float bh[2], bl[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) { bh[e] = g2_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                    g2_mma_tf32(pvm[df], ah, bh, pvm[df]);
                    g2_mma_tf32(pv1[df], ah, bl, pv1[df]);
                    g2_mma_tf32(pv2[df], al, bh, pv2[df]);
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
                if (gi < T) {
                    float L = sL[lh * G2_QROWS + row];
                    float acc = pvm[df][e] + pv1[df][e] + pv2[df][e];
                    O[(size_t)gi * 768 + head * 64 + dim] = acc / L;
                }
            }
        }
    }
}

// smem (floats): sQh 2*32*64 = 4096; sKh/sVt 2*2048 each = 8192; sSc/sW
// 2*1024 each = 4096; state 3*2*32 = 192 — total 16576 floats = 66,304 B
// (needs the >48KB opt-in; under the GB10's 99KB cap).
static bool g2_attr_done = false;
static void g2_tensor_flash_launch(const float* qkv, float* attn,
                                  int T, float scale) {
    const size_t smem_bytes = (size_t)(G2_HTILE * G2_QROWS * G2_D +
                                      2 * G2_HTILE * G2_KTILE * G2_D +
                                      2 * G2_HTILE * G2_QROWS * G2_KTILE +
                                      3 * G2_HTILE * G2_QROWS) * 4;
    if (!g2_attr_done) {
        cudaFuncSetAttribute(g2_tensor_flash,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        g2_attr_done = true;
    }
    dim3 grid((T + G2_QROWS - 1) / G2_QROWS, 12 / G2_HTILE);
    g2_tensor_flash<<<grid, 512, smem_bytes>>>(qkv, attn, T, scale);
    cudaDeviceSynchronize();
}

// sm_121 dispatch: 3xTF32 tensor flash for T >= 32 (partial tiles are
// exact by zero-staging + -inf masking — the T=31/33/63/40/1023 probes
// all measure 0/3072 bad cells), shipped CUDA-core flash for T < 32;
// all other stages delegate to gpt2_cuda_core_solve unchanged.
extern "C" void solve(const float* x, const float* weights,
                      float* output, int seq_len) {
    const int T = seq_len;
    if (T >= G2_QROWS) {
        gpt2_cuda_core_solve(x, weights, output, seq_len,
                            g2_tensor_flash_launch);
        return;
    }
    gpt2_cuda_core_solve(x, weights, output, seq_len, nullptr);
}
