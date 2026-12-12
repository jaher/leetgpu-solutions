// =====================================================================================
// gated-attention (LeetGPU #147, hard) — GB10 (sm_121) variant.
// Causal multi-head SDPA where each head's output is element-wise multiplied
// by a sigmoid gate computed from the layer input: G = X·W_g (M x d_model),
// head j's gate is the column block [j·dk, (j+1)·dk) of G. Perf shape
// M=4096, d_model=512, h=8 (dk=64) — 8.6 GFLOP causal attention + 2.1
// GFLOP gate GEMM.
//
// ROUND-18 TENSOR PATH — 3xTF32 mma.sync m16n8k8 fused flash for the
// perf-shape class (dk == 64, d_model == 512, M >= 32): one block covers
// 32 query rows of ONE head as two 16-row A tiles (grid = (M/32, h));
// QK^T and PV both run as mma.sync with the online-softmax state in smem
// between the phases; the K/V tile (64 keys) is staged once per block for
// both tiles. Warp decode: tile = warp>>3, role = warp&7 — role is the QK
// key chunk (8 of 64 keys) in the QK phase AND the PV dim slice (8 of 64
// dims, 1 mma chain) in the PV phase, so every (tile, role) assignment is
// UNIQUE (no duplicate mma work) and each PV warp owns ALL 64 keys of its
// dim slice (accumulators are never split across warps — the MHCA
// KTILE=64 lesson).
//
// The online softmax runs as a TWO-THREAD-PER-ROW split pass: lanes (2r,
// 2r+1) of one warp each cover half the 64-key score row and combine
// their (max, sum) halves with one shfl_xor(1) — halving the serial exp
// chain of the thread-per-row design measured at 9.85 ms (split: 6.83).
// Participation is WARP-UNIFORM (every lane of the two softmax warps runs
// the shuffles; rows >= M contribute neutral values and skip only the
// state write) — a partial-warp shuffle with a full mask is the hang
// class this kernel's first draft hit. The exp weights are computed
// ONCE relative to the half max and rescaled in place (2 scale exps per
// thread), not recomputed per element.
//
// ACCURACY (tolerance gate): the harness checks 2e-3 + 2e-3*|ref|
// against a double reference. Plain tf32 was probed first (host emulation
// of the exact hardware arithmetic, /tmp/ga18/probe_tol.cpp, with
// cvt.rna.tf32.f32's ties-away rounding device-measured by
// probe_rna.cu): 0 bad cells at the full perf shape across 5 seeds but
// at worst 0.37x the bar — a 2.7x, seed-dependent margin. 3xTF32
// split-precision (hi = tf32(x), lo = x - hi; C = Ah*Bh + Ah*Bl + Al*Bh,
// the matrix-multiplication T52 scheme, corrections merged once per
// k-tile) measures worst 1.7e-7 — four orders below the bar — and the
// full fused kernel measures 0 bad cells end-to-end (device probe
// /tmp/ga18/probe32_final.cu: full sweeps M=16/33/64/127, sampled
// M=256/1024/4096 — worst 0.0004x the bar). The split is FREE:
// plain-tf32 and 3xTF32 bench identically (13.53 vs 13.58 ms on the
// 16-row prototype — the kernel is memory/softmax-bound, not
// mma-bound). 3xTF32 ships.
//
// The gate GEMM keeps the shipped regblock kernel (measured 0.251 ms
// isolated = 8.4 TFLOPS, ~4% of the pipelined total; a tensor rewrite
// could save at most ~0.15 ms and is adjudicated NO-GO in
// PERFORMANCE.md). The sigmoid gate fuses into the output write exactly
// as shipped: O = acc/L / (1 + e^(-G)).
//
// All other shapes (dk != 64, d_model != 512, M < 32) fall through to
// the shipped CUDA-core kernels in solution_common.cuh
// (ga_cuda_core_solve). sm_90/sm_100 keep the CUDA-core kernels entirely
// (mma.sync tf32 PTX is ptxas-rejected on sm_90; no H100/B200 on this
// box).
// =====================================================================================
#include "solution_common.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#define GAT_QROWS 32
#define GAT_KTILE 64
#define GAT_D 64

__device__ __forceinline__ float gat_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void gat_mma_tf32(float* d, const float* a, const float* b,
                                            const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// grid (M/32, h), 512 threads. Requires dk == 64 and d_model == 512.
// Out-of-range q rows stage as zeros; keys beyond the causal diagonal or
// past M mask to -inf (exp -> 0), so partial tiles at any M are exact.
__global__ void __launch_bounds__(512)
gat_tensor_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                  const float* __restrict__ V, const float* __restrict__ G,
                  float* __restrict__ out, int M, int d_model, float scale) {
    extern __shared__ float smem[];
    float* sQ  = smem;                        // [32][64] q rows of this head
    float* sK  = sQ + GAT_QROWS * GAT_D;      // [64][64] K tile
    float* sVt = sK + GAT_KTILE * GAT_D;      // [64][64] V tile, [dim][krow]
    float* sSc = sVt + GAT_D * GAT_KTILE;     // [32][64] score tile
    float* sW  = sSc + GAT_QROWS * GAT_KTILE; // [32][64] exp weights
    float* sM  = sW + GAT_QROWS * GAT_KTILE;  // [32] running max
    float* sL  = sM + GAT_QROWS;              // [32] running sum
    float* sRs = sL + GAT_QROWS;              // [32] this-tile rescale

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int head = blockIdx.y;
    const int head_off = head * GAT_D;
    const int row0 = blockIdx.x * GAT_QROWS;
    const int tile = warp >> 3;    // 16-row tile 0/1
    const int role = warp & 7;     // QK key chunk / PV dim slice

    // ---- stage Q rows (zeros out of range); row stride = d_model
    for (int idx = tid; idx < GAT_QROWS * GAT_D; idx += 512) {
        int r = idx / GAT_D, c = idx % GAT_D;
        int i = row0 + r;
        float v = 0.f;
        if (i < M) v = Q[(size_t)i * d_model + head_off + c];
        sQ[r * GAT_D + c] = v;
    }
    for (int idx = tid; idx < GAT_QROWS; idx += 512) {
        sM[idx] = -CUDART_INF_F;
        sL[idx] = 0.f;
        sRs[idx] = 0.f;   // invalid rows keep a neutral rescale
    }
    __syncthreads();

    // PV register accumulators: warp role covers dims [role*8, +8) — 1
    // mma chain x 4 regs x 3 (main + corrections). All 64 keys of each
    // k-tile accumulate HERE, in one warp's registers — never split.
    float pvm[4], pv1[4], pv2[4];
    #pragma unroll
    for (int e = 0; e < 4; e++) { pvm[e] = 0.f; pv1[e] = 0.f; pv2[e] = 0.f; }

    const int row_hi = min(M - 1, row0 + GAT_QROWS - 1);
    const int nk = row_hi + 1;               // union causal prefix length
    for (int k0 = 0; k0 < nk; k0 += GAT_KTILE) {
        const int tn = min(GAT_KTILE, nk - k0);
        // ---- stage K tile + V tile (transposed); the head block is 64
        // contiguous floats within each K/V row — float4 vector loads
        // (2 per thread per tile; the sVt write is a transposed scatter
        // and stays scalar)
        {
            const int c4 = GAT_D / 4;   // 16 float4 per row
            for (int idx = tid; idx < GAT_KTILE * c4; idx += 512) {
                int r = idx / c4, q = idx % c4;
                int pos = k0 + r;
                float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 vv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r < tn) {
                    size_t off = (size_t)pos * d_model + head_off + q * 4;
                    kv = *(const float4*)(K + off);
                    vv = *(const float4*)(V + off);
                }
                float* krow = sK + r * GAT_D + q * 4;
                krow[0] = kv.x; krow[1] = kv.y; krow[2] = kv.z; krow[3] = kv.w;
                float* vcol = sVt + (q * 4) * GAT_KTILE + r;
                vcol[0] = vv.x; vcol[GAT_KTILE] = vv.y;
                vcol[2 * GAT_KTILE] = vv.z; vcol[3 * GAT_KTILE] = vv.w;
            }
        }
        __syncthreads();

        // ---- QK phase: warp covers krows [role*8, +8) of this tile; the
        // 8 roles tile the 64-key chunk (every assignment unique).
        {
            const int krow = role * 8 + g;
            float cm[4] = {0,0,0,0}, c1[4] = {0,0,0,0}, c2[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4], b_raw[2];
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    // fragment layout (maptest-validated): reg r holds cell
                    // (row = g + 8*(r&1), k = t + 4*(r>>1)) — nibble-swapped
                    // vs the naive guess
                    int row = tile * 16 + g + 8 * (r & 1);
                    a_raw[r] = sQ[row * GAT_D + ks * 8 + t + 4 * (r >> 1)];
                }
                b_raw[0] = sK[krow * GAT_D + ks * 8 + t];
                b_raw[1] = sK[krow * GAT_D + ks * 8 + t + 4];
                float ah[4], al[4], bh[2], bl[2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = gat_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                #pragma unroll
                for (int e = 0; e < 2; e++) { bh[e] = gat_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                gat_mma_tf32(cm, ah, bh, cm);
                gat_mma_tf32(c1, ah, bl, c1);
                gat_mma_tf32(c2, al, bh, c2);
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int row = tile * 16 + g + 8 * (e >> 1);
                int kcol = role * 8 + 2 * t + (e & 1);
                int gi = row0 + row;
                int gj = k0 + kcol;
                float v = (cm[e] + c1[e] + c2[e]) * scale;
                sSc[row * GAT_KTILE + kcol] =
                    (gj <= gi && gj < M) ? v : -CUDART_INF_F;
            }
        }
        __syncthreads();

        // ---- softmax update: TWO threads per row (lanes 2r, 2r+1 of one
        // warp), each covering half the 64-key row; the pair combines its
        // (max, sum) halves with one shfl_xor(1). Participation is
        // WARP-UNIFORM — every lane of the two warps runs the shuffles;
        // rows >= M contribute neutral values and skip only the state
        // write. exp(s - max) is computed ONCE into the w row (relative
        // to the half max) and rescaled IN PLACE by the two scale
        // factors — no second exp pass.
        if (tid < 2 * GAT_QROWS) {
            int rr = tid >> 1;
            int half = tid & 1;
            int gi = row0 + rr;
            const float* sc = sSc + rr * GAT_KTILE + half * (GAT_KTILE / 2);
            float mx = -CUDART_INF_F;
            for (int kk = 0; kk < GAT_KTILE / 2; kk++) mx = fmaxf(mx, sc[kk]);
            float* w = sW + rr * GAT_KTILE + half * (GAT_KTILE / 2);
            float sum = 0.f;
            for (int kk = 0; kk < GAT_KTILE / 2; kk++) {
                float e = __expf(sc[kk] - mx);
                w[kk] = e;
                sum += e;
            }
            // combine with the partner half (same warp, adjacent lane)
            float mx_o = __shfl_xor_sync(0xffffffffu, mx, 1);
            float mn = fmaxf(mx, mx_o);
            float f_self = (mx == -CUDART_INF_F) ? 0.f : __expf(mx - mn);
            float sum_o = __shfl_xor_sync(0xffffffffu, sum, 1);
            float tot = sum * f_self + sum_o *
                ((mx_o == -CUDART_INF_F) ? 0.f : __expf(mx_o - mn));
            for (int kk = 0; kk < GAT_KTILE / 2; kk++) w[kk] *= f_self;
            // joint running-state update
            float m0 = sM[rr];
            float mxj = fmaxf(m0, mn);
            float rs = (m0 == -CUDART_INF_F) ? 0.f : __expf(m0 - mxj);
            float w_denom_fix = (mn == -CUDART_INF_F) ? 0.f : __expf(mn - mxj);
            // w row is now relative to mn; make it relative to mxj
            for (int kk = 0; kk < GAT_KTILE / 2; kk++) w[kk] *= w_denom_fix;
            if (gi < M) {
                sM[rr] = mxj;
                sL[rr] = sL[rr] * rs + tot * w_denom_fix;
                sRs[rr] = rs;
            }
        }
        __syncthreads();

        // ---- rescale PV accumulators by sRs[row] for the rows this lane
        // holds (rows g and g+8 of the tile), then accumulate this tile's
        // PV. The correction accumulators merge ONCE per k-tile (the T52
        // trap).
        {
            float rs0, rs1;
            rs0 = sRs[tile * 16 + g];
            rs1 = sRs[tile * 16 + g + 8];
            #pragma unroll
            for (int e = 0; e < 4; e++) { pvm[e] *= (e >> 1) ? rs1 : rs0; pv1[e] *= (e >> 1) ? rs1 : rs0; pv2[e] *= (e >> 1) ? rs1 : rs0; }
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4];
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    int row = tile * 16 + g + 8 * (r & 1);
                    a_raw[r] = sW[row * GAT_KTILE + ks * 8 + t + 4 * (r >> 1)];
                }
                float ah[4], al[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = gat_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e]; }
                int dim = role * 8 + g;
                float b_raw[2];
                // V is staged transposed ([dim][krow]); the hardware
                // takes k from the fast index — dbg13-validated
                b_raw[0] = sVt[dim * GAT_KTILE + ks * 8 + t];
                b_raw[1] = sVt[dim * GAT_KTILE + ks * 8 + t + 4];
                float bh[2], bl[2];
                #pragma unroll
                for (int e = 0; e < 2; e++) { bh[e] = gat_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                gat_mma_tf32(pvm, ah, bh, pvm);
                gat_mma_tf32(pv1, ah, bl, pv1);
                gat_mma_tf32(pv2, al, bh, pv2);
            }
        }
        __syncthreads();
    }

    // ---- merge corrections and store O = acc / L * sigmoid(gate). Lane
    // (g,t) e holds cell (row = tile*16 + g + 8*(e>>1), dim = role*8 +
    // 2t + (e&1)).
    #pragma unroll
    for (int e = 0; e < 4; e++) {
        int row = tile * 16 + g + 8 * (e >> 1);
        int dim = role * 8 + 2 * t + (e & 1);
        int gi = row0 + row;
        if (gi < M) {
            float L = sL[row];
            float acc = pvm[e] + pv1[e] + pv2[e];
            float gate = G[(size_t)gi * d_model + head_off + dim];
            out[(size_t)gi * d_model + head_off + dim] =
                acc / L / (1.0f + __expf(-gate));
        }
    }
}

// smem layout (floats): sQ 32*64 = 2048; sK/sVt 4096 each; sSc/sW 2048
// each; state 3*32 = 96 — total 14432 floats = 57,728 B (needs the
// >48KB opt-in; well under the GB10's 99KB cap).
static bool gat_attr_done = false;
static void gat_tensor_solve(const float* Q, const float* K, const float* V,
                             const float* G, float* output, int M, int d_model) {
    const size_t smem_bytes = (size_t)(GAT_QROWS * GAT_D +
                                      2 * GAT_KTILE * GAT_D +
                                      2 * GAT_QROWS * GAT_KTILE +
                                      3 * GAT_QROWS) * 4;
    if (!gat_attr_done) {
        cudaFuncSetAttribute(gat_tensor_kernel,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        gat_attr_done = true;
    }
    float scale = rsqrtf((float)GAT_D);
    dim3 grid((M + GAT_QROWS - 1) / GAT_QROWS, d_model / GAT_D);
    gat_tensor_kernel<<<grid, 512, smem_bytes>>>(Q, K, V, G, output,
                                                M, d_model, scale);
    cudaDeviceSynchronize();
}

// Gate GEMM launcher (the shipped regblock kernel, verbatim): G = X·W_g.
static void ga_gate_launch(const float* X, const float* W_g, float* G,
                           int M, int d_model) {
    dim3 tblk(16, 16);
    ga_gate_kernel<<<dim3((d_model + GN - 1) / GN, (M + GB - 1) / GB), tblk>>>(
        X, W_g, G, M, d_model);
}

// ROUND-27: the gate scratch G (M*d_model*4 = 8.4 MB at the perf shape) was
// cudaMalloc/cudaFree'd per call — measured 0.396 ms of malloc+free per call,
// 5.6% of the 7.014 ms baseline. Cached in a private-stream pool (the
// round-26 pattern: cudaMallocAsync on a private stream, grow-only, so the
// caller's own buffers are not disturbed by a freed block being reused).
static float* g_ga_pool = nullptr;
static size_t g_ga_pool_cap = 0;
static cudaStream_t g_ga_stream = nullptr;

// sm_121 dispatch: tensor flash for the perf-shape class (dk == 64,
// d_model == 512, M >= 32 — partial tiles exact by zero-staging + -inf
// masking); the gate GEMM keeps the shipped regblock; everything else
// takes the shipped CUDA-core kernels (ga_cuda_core_solve).
extern "C" void solve(const float* Q, const float* K, const float* V,
                      const float* X, const float* W_g, float* output,
                      int M, int d_model, int h) {
    int dk = d_model / h;
    if (dk == GAT_D && d_model == 8 * GAT_D && M >= GAT_QROWS) {
        size_t need = (size_t)M * d_model * 4;
        if (g_ga_pool_cap < need) {
            if (!g_ga_stream) cudaStreamCreate(&g_ga_stream);
            if (g_ga_pool) {
                cudaFreeAsync(g_ga_pool, g_ga_stream);
                cudaStreamSynchronize(g_ga_stream);
            }
            cudaMallocAsync((void**)&g_ga_pool, need, g_ga_stream);
            g_ga_pool_cap = need;
        }
        float* G = g_ga_pool;
        ga_gate_launch(X, W_g, G, M, d_model);
        gat_tensor_solve(Q, K, V, G, output, M, d_model);
        return;
    }
    ga_cuda_core_solve(Q, K, V, X, W_g, output, M, d_model, h);
}
