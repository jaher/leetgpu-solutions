// =====================================================================================
// llama-transformer-block (LeetGPU #93, hard) — GB10 (sm_121) variant.
// Llama-style decoder block: RMSNorm (no bias), GQA (8 Q heads / 2 KV
// heads, dk=64), RoPE on Q/K, CAUSAL attention, SwiGLU FFN (1408).
// Perf shape T=2048 (~15.8 GFLOP: 9.4 GEMM + 2.1 causal attention + the
// rest norms/RoPE/GLU/residuals).
//
// ROUND-21 TENSOR PATH — 3xTF32 mma.sync m16n8k8 fused flash for the
// attention stage, transplanted from the shipped gpt2-block tensor flash
// with the llama GQA decode. Fresh per-stage timing of the shipped
// pipeline (/tmp/l21/probe_stage.cu, best-of-5) puts the 8-launch
// CUDA-core flash at 6.055 ms of the 9.002 ms kernel sum — the seven
// regblock GEMMs together are only 2.75 ms (already adjudicated: the
// gated-attention round measured this exact GEMM family at 8.4 TFLOPS;
// a tensor rewrite bounds under 10% of the total and carries the
// swiglu-chain amplification risk), so the attention stage is the
// dominant tensorizable cost.
//
// Geometry (gpt2-block family, validated end-to-end): grid
// (ceil(T/32), 4), 512 threads. blockIdx.y = Q-head PAIR y; the two
// local heads lh = (warp>>2)&1 are Q heads 2y and 2y+1, which share one
// KV head (2y)/4 = y/2 — both heads of a pair lie in the same GQA group
// of 4, so one K/V stage serves the pair. Warp decode: tile = warp>>3
// (16-row half of the 32-row block), lh as above, role = warp&3 (QK key
// chunk / PV dim pair). Out-of-range query rows stage as zeros (softmax
// state stays -inf/0, no store); keys past the causal bound mask to -inf
// (exp -> exactly 0). The key walk runs to the block-wide union bound
// m_hi = min(T-1, row0+31) — per-warp bounds would leave smem rows
// unstaged (the round-6 staging lesson).
//
// CAUSAL: only key tiles with k0 <= m_hi are visited (about half the
// T^2 work); inside a tile the per-cell mask gk <= gr applies. The
// kernel is exact at EVERY T (no T%32 gate): partial tiles stage zeros /
// mask -inf, probe-verified at T=31/33/63/65/96/511/1023/2048 plus the
// REAL chain (RMSNorm -> QKV -> RoPE -> attention, harness input
// distribution) at T=31/64/256/2048 — 0 bad cells everywhere.
//
// ACCURACY (tolerance gate): harness bar 2e-3 + 2e-3*|ref| against a
// CPU double reference. Host dot probe (/tmp/l21/probe_tol.cpp) at the
// post-RMSNorm+projection input scale: plain tf32 QK leaves worst raw
// score error 2.9e-3..1.9e-1 (sc=1..8, D=64) — over the bar before the
// softmax acts; 3xTF32 split-precision (hi = tf32(x), lo = x - hi;
// C = Ah*Bh + Ah*Bl + Al*Bh) measures 3.8e-7..2.4e-5, 3-4 orders under
// it. PV uses the same 3x split on (weights, V). End-to-end the
// attention output feeds W_O and two residual adds; the REAL-chain probe
// measures 0/2560 sampled cells outside the bar at the perf shape.
//
// Everything else — RMSNorm, the 7 regblock GEMMs, RoPE, SwiGLU, and
// the residual adds — stays in solution_common.cuh
// (llama_cuda_core_solve). sm_90/sm_100 keep the CUDA-core kernels
// entirely (mma.sync tf32 PTX is ptxas-rejected on sm_90; no H100/B200
// on this box).
// =====================================================================================
#include "solution_common.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#define L21_QROWS 32
#define L21_KTILE 32
#define L21_D 64

__device__ __forceinline__ float l21_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void l21_mma_tf32(float* d, const float* a, const float* b,
                                            const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// grid (ceil(T/32), 4), 512 threads. Q (T,512) head h at col h*64;
// K/V (T,128) kv head hk at col hk*64; Q head 2y+lh uses KV head y/2.
// O (T,512) head 2y+lh at col (2y+lh)*64.
__global__ void __launch_bounds__(512)
l21_tensor_flash(const float* __restrict__ Q, const float* __restrict__ K,
                 const float* __restrict__ V, float* __restrict__ O,
                 int T, float scale) {
    extern __shared__ float smem[];
    float* sQ  = smem;                        // [2][32][64] local heads
    float* sKV = sQ + 2 * L21_QROWS * L21_D;  // [32][64] K tile, then V^T
    float* sSc = sKV + L21_KTILE * L21_D;     // [2][32][32] scores -> weights
    float* sM  = sSc + 2 * L21_QROWS * L21_KTILE;  // [2][32]
    float* sL  = sM + 2 * L21_QROWS;
    float* sRs = sL + 2 * L21_QROWS;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * L21_QROWS;
    const int tile = warp >> 3;              // 16-row half
    const int lh = (warp >> 2) & 1;          // local head of the pair
    const int role = warp & 3;               // key/dim role
    const int head = 2 * blockIdx.y + lh;
    const int kvh = blockIdx.y >> 1;         // shared KV head of the pair

    // ---- stage Q rows for BOTH local heads (zeros out of range) + state
    for (int idx = tid; idx < 2 * L21_QROWS * L21_D; idx += 512) {
        int hh = idx / (L21_QROWS * L21_D);
        int rem = idx % (L21_QROWS * L21_D);
        int r = rem / L21_D, c = rem % L21_D;
        int gi = row0 + r;
        float v = 0.f;
        if (gi < T) v = Q[(size_t)gi * 512 + (2 * blockIdx.y + hh) * 64 + c];
        sQ[(hh * L21_QROWS + r) * L21_D + c] = v;
    }
    for (int idx = tid; idx < 2 * L21_QROWS; idx += 512) {
        sM[idx] = -CUDART_INF_F;
        sL[idx] = 0.f;
    }
    __syncthreads();

    // PV register accumulators: warp (tile, lh, role) covers dims
    // [role*16, +16) for its tile's 16 rows — 2 df fragments of 8 x 3
    // (3xTF32). All 32 keys of each k-tile accumulate HERE, in one
    // warp's registers (never split across warps).
    float pvm[2][4], pv1[2][4], pv2[2][4];
    #pragma unroll
    for (int f = 0; f < 2; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) { pvm[f][e] = 0.f; pv1[f][e] = 0.f; pv2[f][e] = 0.f; }

    // CAUSAL walk: union of the block's causal key sets = [0, m_hi]
    // (block-wide bound; per-warp bounds leave smem rows unstaged).
    const int m_hi = min(T - 1, row0 + L21_QROWS - 1);
    for (int k0 = 0; k0 <= m_hi; k0 += L21_KTILE) {
        const int tn = min(L21_KTILE, m_hi - k0 + 1);
        // ---- stage K tile for the pair's shared KV head
        for (int idx = tid; idx < L21_KTILE * L21_D; idx += 512) {
            int r = idx / L21_D, c = idx % L21_D;
            int pos = k0 + r;
            float v = 0.f;
            if (r < tn) v = K[(size_t)pos * 128 + kvh * 64 + c];
            sKV[r * L21_D + c] = v;
        }
        __syncthreads();

        // ---- QK phase: warp covers rows [tile*16, +16) of head lh,
        // keys [role*8, +8) — ONE mma n-window of 8.
        {
            float cm[4], c1[4], c2[4];
            #pragma unroll
            for (int e = 0; e < 4; e++) { cm[e] = 0.f; c1[e] = 0.f; c2[e] = 0.f; }
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4], b_raw[2];
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    a_raw[r] = sQ[(lh * L21_QROWS + tile * 16 + g + 8 * (r & 1)) * L21_D +
                                  ks * 8 + t + 4 * (r >> 1)];
                b_raw[0] = sKV[(role * 8 + g) * L21_D + ks * 8 + t];
                b_raw[1] = sKV[(role * 8 + g) * L21_D + ks * 8 + t + 4];
                float ah[4], al[4], bh[2], bl[2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = l21_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int e = 0; e < 2; e++) { bh[e] = l21_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                l21_mma_tf32(cm, ah, bh, cm);
                l21_mma_tf32(c1, ah, bl, c1);
                l21_mma_tf32(c2, al, bh, c2);
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int r = tile * 16 + g + 8 * (e >> 1);
                int kc = role * 8 + 2 * t + (e & 1);
                int gr = row0 + r;
                int gk = k0 + kc;
                // causal mask on global indices
                bool allowed = (gr < T) && (gk <= gr);
                float v = (cm[e] + c1[e] + c2[e]) * scale;
                sSc[(lh * L21_QROWS + r) * L21_KTILE + kc] =
                    allowed ? v : -CUDART_INF_F;
            }
        }
        __syncthreads();

        // ---- softmax update: thread per (head,row) over the full 32-key
        // row. mn = max(m, max_k s); rs = exp(m - mn);
        // L = L*rs + sum exp(s - mn); weights overwrite scores in place.
        for (int hr = tid; hr < 2 * L21_QROWS; hr += 512) {
            int hh = hr / L21_QROWS, r = hr % L21_QROWS;
            int gr = row0 + r;
            if (gr >= T) continue;
            float* sc = sSc + (hh * L21_QROWS + r) * L21_KTILE;
            float m0 = sM[hr];
            float mx = m0;
            for (int kk = 0; kk < L21_KTILE; kk++) mx = fmaxf(mx, sc[kk]);
            float sum = 0.f;
            for (int kk = 0; kk < L21_KTILE; kk++) {
                float e = (sc[kk] == -CUDART_INF_F) ? 0.f : __expf(sc[kk] - mx);
                sc[kk] = e;
                sum += e;
            }
            float rs = (m0 == -CUDART_INF_F) ? 0.f : __expf(m0 - mx);
            sM[hr] = mx;
            sL[hr] = sL[hr] * rs + sum;
            sRs[hr] = rs;
        }
        __syncthreads();

        // ---- rescale PV accumulators for the rows this lane holds, then
        // restage V^T into the shared K/V buffer and accumulate this tile.
        {
            float rs0 = sRs[lh * L21_QROWS + tile * 16 + g];
            float rs1 = sRs[lh * L21_QROWS + tile * 16 + g + 8];
            #pragma unroll
            for (int f = 0; f < 2; f++) {
                pvm[f][0] *= rs0; pvm[f][1] *= rs0; pvm[f][2] *= rs1; pvm[f][3] *= rs1;
                pv1[f][0] *= rs0; pv1[f][1] *= rs0; pv1[f][2] *= rs1; pv1[f][3] *= rs1;
                pv2[f][0] *= rs0; pv2[f][1] *= rs0; pv2[f][2] *= rs1; pv2[f][3] *= rs1;
            }
        }
        __syncthreads();                        // K tile consumed; reuse buffer
        {
            // V^T: [dim][krow], k in the fast index (geom_pv-validated)
            for (int idx = tid; idx < L21_KTILE * L21_D; idx += 512) {
                int r = idx / L21_D, c = idx % L21_D;   // r = key row, c = dim
                int pos = k0 + r;
                float v = 0.f;
                if (r < tn) v = V[(size_t)pos * 128 + kvh * 64 + c];
                sKV[c * L21_KTILE + r] = v;
            }
        }
        __syncthreads();
        {
            #pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                float a_raw[4];
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    a_raw[r] = sSc[(lh * L21_QROWS + tile * 16 + g + 8 * (r & 1)) * L21_KTILE +
                                   ks * 8 + t + 4 * (r >> 1)];
                float ah[4], al[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = l21_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int df = 0; df < 2; df++) {
                    int dim = role * 16 + df * 8 + g;
                    float b_raw[2];
                    b_raw[0] = sKV[dim * L21_KTILE + ks * 8 + t];
                    b_raw[1] = sKV[dim * L21_KTILE + ks * 8 + t + 4];
                    float bh[2], bl[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) { bh[e] = l21_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                    l21_mma_tf32(pvm[df], ah, bh, pvm[df]);
                    l21_mma_tf32(pv1[df], ah, bl, pv1[df]);
                    l21_mma_tf32(pv2[df], al, bh, pv2[df]);
                }
            }
        }
        __syncthreads();
    }

    // ---- merge corrections, store O = acc / L. Lane (g,t) reg e holds
    // cell (row = tile*16 + g + 8*(e>>1), dim = role*16 + df*8 + 2t + (e&1)).
    #pragma unroll
    for (int df = 0; df < 2; df++) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int r = tile * 16 + g + 8 * (e >> 1);
            int dim = role * 16 + df * 8 + 2 * t + (e & 1);
            int gr = row0 + r;
            if (gr < T) {
                float L = sL[lh * L21_QROWS + r];
                float acc = pvm[df][e] + pv1[df][e] + pv2[df][e];
                O[(size_t)gr * 512 + head * 64 + dim] = acc / L;
            }
        }
    }
}

// smem (floats): sQ 2*32*64 = 4096; sKV 32*64 = 2048 (K/V shared);
// sSc 2*32*32 = 2048; state 3*2*32 = 192 — total 8384 floats = 33,536 B
// (needs the >48KB opt-in? no — under 48KB, but set the attribute anyway
// for the dynamic-smem path).
static bool l21_attr_done = false;
static void l21_tensor_flash_launch(const float* q, const float* k, const float* v,
                                   float* attn, int T) {
    const size_t smem_bytes = (size_t)(2 * L21_QROWS * L21_D + L21_KTILE * L21_D +
                                      2 * L21_QROWS * L21_KTILE +
                                      3 * 2 * L21_QROWS) * 4;
    if (!l21_attr_done) {
        cudaFuncSetAttribute(l21_tensor_flash,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        l21_attr_done = true;
    }
    dim3 grid((T + L21_QROWS - 1) / L21_QROWS, 4);
    l21_tensor_flash<<<grid, 512, smem_bytes>>>(q, k, v, attn, T, 0.125f);
}

// sm_121 dispatch: the 3xTF32 tensor flash for every T (partial tiles are
// exact by zero-staging + -inf masking — probe-verified at the edge
// shapes); all other stages delegate to llama_cuda_core_solve unchanged.
extern "C" void solve(const float* x, const float* weights, const float* cos,
                      const float* sin, float* output, int seq_len) {
    llama_cuda_core_solve(x, weights, cos, sin, output, seq_len,
                         l21_tensor_flash_launch);
}
