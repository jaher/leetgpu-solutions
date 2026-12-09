// =====================================================================================
// fused-rope-causal-attention (LeetGPU #153, hard) — GB10 (sm_121) variant.
// Rotate-half RoPE fused into causal GQA attention. Perf shape Hq=16, Hkv=4
// (group 4), S=4096, d=64 — 17.2 GFLOP of causal attention.
//
// ROUND-18 TENSOR PATH — 3xTF32 mma.sync m16n8k8 fused flash for the
// perf-shape class (group 4, d=64, S >= 64): one block per (16 query rows,
// kv head) covers the 4 query heads of that kv head, QK^T and PV both run
// as mma.sync with the online-softmax state in smem between the two phases.
// RoPE stays exact fp32 elementwise in the staging loops (the tables are
// arbitrary — no cos(i-j) factorization shortcut exists — and the rotation
// is folded into staging exactly as in the shipped kernel: K rows are
// staged pre-rotated with row j of the tables, q rows with row i).
//
// ACCURACY (tolerance gate): the platform checks 1e-5 + 1e-5·|ref| against
// a double reference. Plain tf32 QK products measure ~1e-2 error on a d=64
// dot — 1000x over the bar before softmax. 3xTF32 split-precision
// (hi = tf32(x), lo = x - hi; C ≈ Ah·Bh + Ah·Bl + Al·Bh, the
// matrix-multiplication T52 scheme) measures worst 4.8e-6 / mean 1.2e-6 on
// |score| ~ 7 (delta-probed /tmp/frwork/score_tile*.cu, 2026-12-08) — the
// same class as the shipped kernel's fp32 sequential accumulation noise, and
// the softmax normalization divides out first-order score error. PV uses the
// same 3xTF32 split on (weights, V). Gate: PASS by probe and end-to-end
// harness run (all 10 spec cases, incl. arbitrary-angle and GQA-mapping
// traps).
//
// All other shapes (group 2, d != 64, tiny S) fall through to the shipped
// CUDA-core kernels in solution_common.cuh (fr_cuda_core_solve) — those are
// GEMV/degenerate shapes where the tensor path has no coverage and the
// shipped kernel is the correct tool. sm_90/sm_100 keep the CUDA-core
// kernels entirely (mma.sync tf32 PTX is ptxas-rejected on sm_90; no
// H100/B200 on this box).
// =====================================================================================
#include "solution_common.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#define FRT_QROWS 16
#define FRT_KTILE 64
#define FRT_D 64

__device__ __forceinline__ float frt_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void frt_mma_tf32(float* d, const float* a, const float* b,
                                            const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// grid (S/16, Hkv), 512 threads. Requires group == 4 and head_dim == 64.
__global__ void __launch_bounds__(512)
fr_tensor_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                 const float* __restrict__ V, const float* __restrict__ cos_t,
                 const float* __restrict__ sin_t, float* __restrict__ out,
                 int Hq, int Hkv, int S, float scale) {
    extern __shared__ float smem[];
    float* sQr = smem;                       // [4][16][64] rotated q rows
    float* sK  = sQr + 4 * 16 * FRT_D;       // [64][64] rotated K tile
    float* sV  = sK + FRT_KTILE * FRT_D;     // [64][64] V tile
    float* sSc = sV + FRT_KTILE * FRT_D;     // [4][16][64] score tile
    float* sW  = sSc + 4 * 16 * FRT_KTILE;   // [4][16][64] exp weights
    float* sM  = sW + 4 * 16 * FRT_KTILE;    // [4][16] running max
    float* sL  = sM + 4 * 16;                // [4][16] running sum
    float* sRs = sL + 4 * 16;                // [4][16] this-tile rescale

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int kvh = blockIdx.y;
    const int row0 = blockIdx.x * FRT_QROWS;
    const int head = warp & 3;
    const int role = warp >> 2;
    const int hq = kvh * 4 + head;
    const bool head_ok = hq < Hq;

    // ---- stage rotated Q rows (rotate-half, row (row0+r) of the tables)
    {
        const int m2 = FRT_D / 2;
        for (int idx = tid; idx < 4 * 16 * FRT_D; idx += 512) {
            int hh = idx / (16 * FRT_D);
            int rem = idx % (16 * FRT_D);
            int r = rem / FRT_D, c = rem % FRT_D;
            int i = row0 + r;
            int qh = kvh * 4 + hh;
            float v = 0.f;
            if (i < S && qh < Hq) {
                const float* q = Q + ((size_t)qh * S + i) * FRT_D;
                int cp = (c < m2) ? (c + m2) : (c - m2);
                int ct = (c < m2) ? c : (c - m2);
                float cs = cos_t[(size_t)i * m2 + ct];
                float sn = sin_t[(size_t)i * m2 + ct];
                if (c < m2) v = q[c] * cs - q[cp] * sn;
                else        v = q[c] * cs + q[cp] * sn;
            }
            sQr[(hh * 16 + r) * FRT_D + c] = v;
        }
    }
    for (int idx = tid; idx < 4 * 16; idx += 512) {
        sM[idx] = -CUDART_INF_F;
        sL[idx] = 0.f;
    }
    __syncthreads();

    // PV register accumulators: warp (head, role=dg) covers dims
    // [dg*16, dg*16+16) — 2 mma chains x 4 regs x 3 (main + corrections).
    float pvm[2][4], pv1[2][4], pv2[2][4];
    #pragma unroll
    for (int f = 0; f < 2; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) { pvm[f][e] = 0.f; pv1[f][e] = 0.f; pv2[f][e] = 0.f; }

    const int row_hi = min(S - 1, row0 + FRT_QROWS - 1);
    const int nk = row_hi + 1;               // union prefix length
    for (int k0 = 0; k0 < nk; k0 += FRT_KTILE) {
        const int tn = min(FRT_KTILE, nk - k0);
        // ---- stage rotated K tile + V tile
        {
            const int m2 = FRT_D / 2;
            for (int idx = tid; idx < FRT_KTILE * FRT_D; idx += 512) {
                int r = idx / FRT_D, c = idx % FRT_D;
                int pos = k0 + r;
                float kv = 0.f, vv = 0.f;
                if (r < tn && pos < S) {
                    size_t off = ((size_t)kvh * S + pos) * FRT_D;
                    int cp = (c < m2) ? (c + m2) : (c - m2);
                    int ct = (c < m2) ? c : (c - m2);
                    float cs = cos_t[(size_t)pos * m2 + ct];
                    float sn = sin_t[(size_t)pos * m2 + ct];
                    if (c < m2) kv = K[off + c] * cs - K[off + cp] * sn;
                    else       kv = K[off + c] * cs + K[off + cp] * sn;
                    vv = V[off + c];
                }
                sK[r * FRT_D + c] = kv;
                sV[c * FRT_KTILE + r] = vv;   // V staged transposed: [dim][krow]
            }
        }
        __syncthreads();

        // ---- QK phase: sub-phase s covers krows [s*32 + role*8, +8);
        // 4 warps x 2 sub-phases = the 64-row tile for this head.
        #pragma unroll
        for (int sub = 0; sub < 2; sub++) {
            const int krow = sub * 32 + role * 8 + g;
            float cm[4] = {0,0,0,0}, c1[4] = {0,0,0,0}, c2[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4], b_raw[2];
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    // fragment layout (maptest-validated): reg r holds cell
                    // (row = g + 8*(r&1), k = t + 4*(r>>1)) — nibbles swapped
                    // vs the naive (r>>1)/(r&1) guess
                    int row = g + 8 * (r & 1);
                    a_raw[r] = sQr[(head * 16 + row) * FRT_D + ks * 8 + t + 4 * (r >> 1)];
                }
                b_raw[0] = sK[krow * FRT_D + ks * 8 + t];
                b_raw[1] = sK[krow * FRT_D + ks * 8 + t + 4];
                float ah[4], al[4], bh[2], bl[2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = frt_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int e = 0; e < 2; e++) { bh[e] = frt_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                frt_mma_tf32(cm, ah, bh, cm);
                frt_mma_tf32(c1, ah, bl, c1);
                frt_mma_tf32(c2, al, bh, c2);
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int row = g + 8 * (e >> 1);
                int kcol = sub * 32 + role * 8 + 2 * t + (e & 1);
                int gi = row0 + row;
                int gj = k0 + kcol;
                float v = (cm[e] + c1[e] + c2[e]) * scale;
                sSc[(head * 16 + row) * FRT_KTILE + kcol] =
                    (gj <= gi && gj < S) ? v : -CUDART_INF_F;
            }
        }
        __syncthreads();

        // ---- softmax update (all 512 threads; thread per (head,row) does
        // the full 64-col row): mn = max(m, max_k s); rs = exp(m - mn);
        // L = L*rs + sum_k exp(s_k - mn); weights w_k stored for PV.
        for (int hr = tid; hr < 4 * 16; hr += 512) {
            int hh = hr >> 4, r = hr & 15;
            int gi = row0 + r;
            if (gi >= S) continue;
            const float* sc = sSc + (hh * 16 + r) * FRT_KTILE;
            float m0 = sM[hr];
            float mx = m0;
            for (int kk = 0; kk < FRT_KTILE; kk++) mx = fmaxf(mx, sc[kk]);
            float* w = sW + (hh * 16 + r) * FRT_KTILE;
            float sum = 0.f;
            for (int kk = 0; kk < FRT_KTILE; kk++) {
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

        // ---- rescale PV accumulators by sRs[head][row] for the rows this
        // lane holds (row = g + 8*(e>>1)), then accumulate this tile's PV.
        // The correction accumulators merge ONCE per k-tile (the T52 trap).
        {
            float rs0, rs1;
            // rows for e in {0,1} = g; for e in {2,3} = g+8
            rs0 = sRs[head * 16 + g];
            rs1 = sRs[head * 16 + g + 8];
            #pragma unroll
            for (int f = 0; f < 2; f++) {
                pvm[f][0] *= rs0; pvm[f][1] *= rs0;
                pvm[f][2] *= rs1; pvm[f][3] *= rs1;
                pv1[f][0] *= rs0; pv1[f][1] *= rs0;
                pv1[f][2] *= rs1; pv1[f][3] *= rs1;
                pv2[f][0] *= rs0; pv2[f][1] *= rs0;
                pv2[f][2] *= rs1; pv2[f][3] *= rs1;
            }
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4];
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    int row = g + 8 * (r & 1);
                    a_raw[r] = sW[(head * 16 + row) * FRT_KTILE + ks * 8 + t + 4 * (r >> 1)];
                }
                float ah[4], al[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = frt_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int df = 0; df < 2; df++) {
                    int dim = role * 16 + df * 8 + g;
                    float b_raw[2];
                    // V is staged transposed ([dim][krow]); the hardware
                    // takes k from the fast index — validated in dbg13
                    b_raw[0] = sV[dim * FRT_KTILE + ks * 8 + t];
                    b_raw[1] = sV[dim * FRT_KTILE + ks * 8 + t + 4];
                    float bh[2], bl[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) { bh[e] = frt_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                    frt_mma_tf32(pvm[df], ah, bh, pvm[df]);
                    frt_mma_tf32(pv1[df], ah, bl, pv1[df]);
                    frt_mma_tf32(pv2[df], al, bh, pv2[df]);
                }
            }
        }
        __syncthreads();
    }

    // ---- merge corrections and store O = acc / L. Lane (g,t) e holds cell
    // (row = g + 8*(e>>1), dim = role*16 + df*8 + 2t + (e&1)).
    if (head_ok) {
        #pragma unroll
        for (int df = 0; df < 2; df++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int row = g + 8 * (e >> 1);
                int dim = role * 16 + df * 8 + 2 * t + (e & 1);
                int gi = row0 + row;
                if (gi < S) {
                    float L = sL[head * 16 + row];
                    float acc = pvm[df][e] + pv1[df][e] + pv2[df][e];
                    out[((size_t)hq * S + gi) * FRT_D + dim] = acc / L;
                }
            }
        }
    }
}

// smem layout (floats): sQr 4*16*64 = 4096; sK/sV/sSc/sW 4096 each; state
// 3*4*16 = 192 — total 20672 floats = 82,688 B (under the 99 KB opt-in).
static bool frt_attr_done = false;
static void frt_solve(const float* Q, const float* K, const float* V,
                      const float* cos, const float* sin, float* output,
                      int num_q_heads, int num_kv_heads, int seq_len) {
    const size_t smem_bytes = (size_t)(5 * 4096 + 192) * 4;
    if (!frt_attr_done) {
        cudaFuncSetAttribute(fr_tensor_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        frt_attr_done = true;
    }
    float scale = rsqrtf(64.0f);
    dim3 grid((seq_len + FRT_QROWS - 1) / FRT_QROWS, num_kv_heads);
    fr_tensor_kernel<<<grid, 512, smem_bytes>>>(Q, K, V, cos, sin, output,
                                               num_q_heads, num_kv_heads,
                                               seq_len, scale);
    cudaDeviceSynchronize();
}


// sm_121 dispatch: tensor path for the perf-shape class, shipped CUDA-core
// kernels for everything else.
extern "C" void solve(const float* Q, const float* K, const float* V,
                      const float* cos, const float* sin, float* output,
                      int num_q_heads, int num_kv_heads,
                      int seq_len, int head_dim) {
    int group = num_q_heads / num_kv_heads;
    if (group == 4 && head_dim == 64 && seq_len >= 64) {
        frt_solve(Q, K, V, cos, sin, output, num_q_heads, num_kv_heads, seq_len);
        return;
    }
    fr_cuda_core_solve(Q, K, V, cos, sin, output, num_q_heads, num_kv_heads,
                       seq_len, head_dim);
}
