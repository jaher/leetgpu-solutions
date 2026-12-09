// =====================================================================================
// grouped-query-attention (LeetGPU #80, medium) — GB10 (sm_121) variant.
// GQA full attention: Q (num_q_heads, S, D), K/V (num_kv_heads, S, D);
// query head h attends to KV head h / (num_q/num_kv). Perf shape Hq=32,
// Hkv=8 (group 4), S=1024, D=128 — 17.2 GFLOP of full attention.
//
// ROUND-18 TENSOR PATH — 3xTF32 mma.sync m16n8k8 fused flash for the
// perf-shape class (group 4, D=128, S >= 16): one block per (16 query
// rows, kv head) covers the 4 query heads of that kv head — the GQA
// tile-sharing trick at the tensor level (K/V tiles staged once for all
// 4 heads). QK^T and PV both run as mma.sync with the online-softmax
// state in smem between the phases; no RoPE/no causal mask here (full
// non-causal attention), so the score tile needs only the out-of-range
// -inf mask.
//
// ACCURACY (tolerance gate): the harness checks 1e-3 + 1e-3*|ref|
// against a double reference on every output element. Plain tf32 QK
// products measure ~1.6e-2 worst error on a D=128 dot (uniform [-2,2]
// inputs, /tmp/gqat18/probe9_d128.cu) — the softmax normalization does
// NOT divide that out (weights shift ~1e-2 relative). 3xTF32
// split-precision (hi = tf32(x), lo = x - hi; C ≈ Ah·Bh + Ah·Bl + Al·Bh,
// the matrix-multiplication T52 scheme, corrections merged once per
// k-tile) measures worst 1.3e-5 raw score error, and end-to-end the
// full flash kernel measures 0/5120 sampled cells outside the harness
// bar at S=1024 and 0/5120 at S=512/127/33/16 (probe_full.cu) — the
// same class as the shipped kernel's own fp32 sequential accumulation
// noise. PV uses the same 3xTF32 split on (weights, V).
//
// All other shapes (group != 4, D != 128, tiny S) fall through to the
// shipped CUDA-core kernel in solution_common.cuh (gqa_cuda_core_solve).
// sm_90/sm_100 keep the CUDA-core kernel entirely (mma.sync tf32 PTX is
// ptxas-rejected on sm_90; no H100/B200 on this box).
// =====================================================================================
#include "solution_common.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#define GQT_QROWS 16
#define GQT_KTILE 32
#define GQT_D 128

__device__ __forceinline__ float gqt_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void gqt_mma_tf32(float* d, const float* a, const float* b,
                                            const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// grid (S/16, Hkv), 512 threads. Requires group == 4 and head_dim == 128.
__global__ void __launch_bounds__(512)
gqa_tensor_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                  const float* __restrict__ V, float* __restrict__ out,
                  int Hq, int Hkv, int S, float scale) {
    extern __shared__ float smem[];
    float* sQ  = smem;                        // [4][16][128] q rows of the 4 heads
    float* sK  = sQ + 4 * 16 * GQT_D;         // [32][128] K tile
    float* sVt = sK + GQT_KTILE * GQT_D;      // [128][32] V tile, [dim][krow]
    float* sSc = sVt + GQT_D * GQT_KTILE;     // [4][16][32] score tile
    float* sW  = sSc + 4 * 16 * GQT_KTILE;    // [4][16][32] exp weights
    float* sM  = sW + 4 * 16 * GQT_KTILE;     // [4][16] running max
    float* sL  = sM + 4 * 16;                 // [4][16] running sum
    float* sRs = sL + 4 * 16;                 // [4][16] this-tile rescale

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int kvh = blockIdx.y;
    const int row0 = blockIdx.x * GQT_QROWS;
    const int head = warp & 3;
    const int role = warp >> 2;
    const int hq = kvh * 4 + head;
    const bool head_ok = hq < Hq;

    // ---- stage Q rows for the 4 heads of this kv head (zeros out of range)
    for (int idx = tid; idx < 4 * 16 * GQT_D; idx += 512) {
        int hh = idx / (16 * GQT_D);
        int rem = idx % (16 * GQT_D);
        int r = rem / GQT_D, c = rem % GQT_D;
        int i = row0 + r;
        int qh = kvh * 4 + hh;
        float v = 0.f;
        if (i < S && qh < Hq) v = Q[((size_t)qh * S + i) * GQT_D + c];
        sQ[(hh * 16 + r) * GQT_D + c] = v;
    }
    for (int idx = tid; idx < 4 * 16; idx += 512) {
        sM[idx] = -CUDART_INF_F;
        sL[idx] = 0.f;
    }
    __syncthreads();

    // PV register accumulators: warp covers dims [role*32, +32) — 4 mma
    // chains x 4 regs x 3 (main + corrections).
    float pvm[4][4], pv1[4][4], pv2[4][4];
    #pragma unroll
    for (int f = 0; f < 4; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) { pvm[f][e] = 0.f; pv1[f][e] = 0.f; pv2[f][e] = 0.f; }

    for (int k0 = 0; k0 < S; k0 += GQT_KTILE) {
        const int tn = min(GQT_KTILE, S - k0);
        // ---- stage K tile + V tile (V transposed: [dim][krow])
        for (int idx = tid; idx < GQT_KTILE * GQT_D; idx += 512) {
            int r = idx / GQT_D, c = idx % GQT_D;
            int pos = k0 + r;
            float kv = 0.f, vv = 0.f;
            if (r < tn) {
                size_t off = ((size_t)kvh * S + pos) * GQT_D;
                kv = K[off + c];
                vv = V[off + c];
            }
            sK[r * GQT_D + c] = kv;
            sVt[c * GQT_KTILE + r] = vv;
        }
        __syncthreads();

        // ---- QK phase: warp (head, role) covers krows [role*8, +8); the
        // 4 role warps tile the 32-row K chunk for this head.
        {
            const int krow = role * 8 + g;
            float cm[4] = {0,0,0,0}, c1[4] = {0,0,0,0}, c2[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 16; ks++) {
                float a_raw[4], b_raw[2];
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    // fragment layout (maptest-validated): reg r holds cell
                    // (row = g + 8*(r&1), k = t + 4*(r>>1))
                    int row = g + 8 * (r & 1);
                    a_raw[r] = sQ[(head * 16 + row) * GQT_D + ks * 8 + t + 4 * (r >> 1)];
                }
                b_raw[0] = sK[krow * GQT_D + ks * 8 + t];
                b_raw[1] = sK[krow * GQT_D + ks * 8 + t + 4];
                float ah[4], al[4], bh[2], bl[2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = gqt_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int e = 0; e < 2; e++) { bh[e] = gqt_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                gqt_mma_tf32(cm, ah, bh, cm);
                gqt_mma_tf32(c1, ah, bl, c1);
                gqt_mma_tf32(c2, al, bh, c2);
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int row = g + 8 * (e >> 1);
                int kcol = role * 8 + 2 * t + (e & 1);
                float v = (cm[e] + c1[e] + c2[e]) * scale;
                sSc[(head * 16 + row) * GQT_KTILE + kcol] =
                    (k0 + kcol < S) ? v : -CUDART_INF_F;
            }
        }
        __syncthreads();

        // ---- softmax update (all 512 threads; thread per (head,row) does
        // the full 32-col row): mn = max(m, max_k s); rs = exp(m - mn);
        // L = L*rs + sum_k exp(s_k - mn); weights w_k stored for PV.
        for (int hr = tid; hr < 4 * 16; hr += 512) {
            int hh = hr >> 4, r = hr & 15;
            int gi = row0 + r;
            if (gi >= S) continue;
            const float* sc = sSc + (hh * 16 + r) * GQT_KTILE;
            float m0 = sM[hr];
            float mx = m0;
            for (int kk = 0; kk < GQT_KTILE; kk++) mx = fmaxf(mx, sc[kk]);
            float* w = sW + (hh * 16 + r) * GQT_KTILE;
            float sum = 0.f;
            for (int kk = 0; kk < GQT_KTILE; kk++) {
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
            rs0 = sRs[head * 16 + g];
            rs1 = sRs[head * 16 + g + 8];
            #pragma unroll
            for (int f = 0; f < 4; f++) {
                pvm[f][0] *= rs0; pvm[f][1] *= rs0; pvm[f][2] *= rs1; pvm[f][3] *= rs1;
                pv1[f][0] *= rs0; pv1[f][1] *= rs0; pv1[f][2] *= rs1; pv1[f][3] *= rs1;
                pv2[f][0] *= rs0; pv2[f][1] *= rs0; pv2[f][2] *= rs1; pv2[f][3] *= rs1;
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                float a_raw[4];
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    int row = g + 8 * (r & 1);
                    a_raw[r] = sW[(head * 16 + row) * GQT_KTILE + ks * 8 + t + 4 * (r >> 1)];
                }
                float ah[4], al[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = gqt_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int df = 0; df < 4; df++) {
                    int dim = role * 32 + df * 8 + g;
                    float b_raw[2];
                    // V is staged transposed ([dim][krow]); the hardware
                    // takes k from the fast index — validated in dbg13
                    b_raw[0] = sVt[dim * GQT_KTILE + ks * 8 + t];
                    b_raw[1] = sVt[dim * GQT_KTILE + ks * 8 + t + 4];
                    float bh[2], bl[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) { bh[e] = gqt_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                    gqt_mma_tf32(pvm[df], ah, bh, pvm[df]);
                    gqt_mma_tf32(pv1[df], ah, bl, pv1[df]);
                    gqt_mma_tf32(pv2[df], al, bh, pv2[df]);
                }
            }
        }
        __syncthreads();
    }

    // ---- merge corrections and store O = acc / L. Lane (g,t) e holds cell
    // (row = g + 8*(e>>1), dim = role*32 + df*8 + 2t + (e&1)).
    if (head_ok) {
        #pragma unroll
        for (int df = 0; df < 4; df++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int row = g + 8 * (e >> 1);
                int dim = role * 32 + df * 8 + 2 * t + (e & 1);
                int gi = row0 + row;
                if (gi < S) {
                    float L = sL[head * 16 + row];
                    float acc = pvm[df][e] + pv1[df][e] + pv2[df][e];
                    out[((size_t)hq * S + gi) * GQT_D + dim] = acc / L;
                }
            }
        }
    }
}

// smem layout (floats): sQ 4*16*128 = 8192; sK/sVt 4096 each; sSc/sW 2048
// each; state 3*64 = 192 — total 20672 floats = 82,688 B (under the 99 KB
// opt-in; the same budget the fused-rope tensor kernel proven on the GB10).
static bool gqt_attr_done = false;
static void gqt_solve(const float* Q, const float* K, const float* V,
                      float* output, int num_q_heads, int num_kv_heads,
                      int seq_len) {
    const size_t smem_bytes = (size_t)(4 * 16 * GQT_D + 2 * GQT_KTILE * GQT_D +
                                      2 * 4 * 16 * GQT_KTILE + 3 * 4 * 16) * 4;
    if (!gqt_attr_done) {
        cudaFuncSetAttribute(gqa_tensor_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        gqt_attr_done = true;
    }
    float scale = rsqrtf((float)GQT_D);
    dim3 grid((seq_len + GQT_QROWS - 1) / GQT_QROWS, num_kv_heads);
    gqa_tensor_kernel<<<grid, 512, smem_bytes>>>(Q, K, V, output,
                                                num_q_heads, num_kv_heads,
                                                seq_len, scale);
    cudaDeviceSynchronize();
}

// sm_121 dispatch: tensor path for the perf-shape class, shipped CUDA-core
// kernel for everything else.
extern "C" void solve(const float* Q, const float* K, const float* V, float* output,
                      int num_q_heads, int num_kv_heads, int seq_len, int head_dim) {
    int group = num_q_heads / num_kv_heads;
    if (group == 4 && head_dim == 128 && seq_len >= 16) {
        gqt_solve(Q, K, V, output, num_q_heads, num_kv_heads, seq_len);
        return;
    }
    gqa_cuda_core_solve(Q, K, V, output, num_q_heads, num_kv_heads, seq_len, head_dim);
}
