// =====================================================================================
// attention-with-sinks (LeetGPU #112, medium) — GB10 (sm_121) variant.
//
// ROUND-21 TENSOR PATH — 6-call 3xTF32 mma.sync m16n8k8 fused flash. The
// shipped warp-per-row kernel executed the two GEMMs of the flash loop
// (QK^T and W·V) on CUDA cores at ~0.79 TF; at the perf shape each query
// touches ~1028 keys, so the kernel performs a genuine 2.4+ GFLOP of dot
// products — tensor-core work. Tensor flash: grid (ceil(M/64),), 64 query
// rows per block, 16 warps/512 threads, 64-key tiles.
//
// KEY WALK (two disjoint segments -> two tile phases, mirroring the exact
// semantics): allowed keys for query i are the sinks [0, min(ns, i+1)) plus
// the window [max(s1end, i-ws+1), i]. Phase 1 walks sink tiles [0, ns);
// phase 2 walks tiles over the BLOCK-UNION window span
// [max(0, row0-ws+1), min(M-1, row0+63)]. The store-epilogue mask applies
// the EXACT per-cell rule on global indices: sink tiles allow pos < ns &&
// pos <= gi; window tiles allow wstart <= pos <= gi with
// wstart = max(min(ns, gi+1), gi-ws+1) — the s1end clip is load-bearing:
// without it the window tiles would re-count the sink keys (probe-caught:
// rows near the sink boundary were 20-100x off; the fix drops the full
// harness-shaped probe to 0 bad cells). Disallowed cells store -inf,
// exp() gives exactly 0 weight — the online-softmax machinery is uniform.
//
// Warp decode (16 warps): QK phase — wt = warp>>2 owns rows [wt*16, +16),
// kr = warp&3 owns keys [kr*16, +16) of the 64-key tile (2 n-fragments ×
// 16 k-steps × 6 = 192 mma/warp/tile). PV phase — the SAME warp owns rows
// [wt*16, +16) × dims [kr*32, +32) and accumulates ALL 64 keys of the tile
// in its own registers (4 d-fragments × 8 k-steps × 6 = 192 mma; the
// multi-head-cross-attention KTILE=64 lesson — accumulators never split
// across warps). K and V tiles share one smem buffer; the score tile is
// updated in place (thread-per-row softmax pass overwrites scores with exp
// weights).
//
// ACCURACY (tolerance gate): harness bar 1e-5 + 1e-5·|ref| against a CPU
// double reference — the tightest bar in the family. Host probe
// (/tmp/aws21/probe_*.cpp) at the harness input scales: plain tf32 QK is
// 20-200x over the bar, and the STANDARD 3xTF32 split (Ah·Bh + Ah·Bl +
// Al·Bh) still leaves the end-to-end worst err/bar at ~200x with 100% of
// cells bad — the PV split's dropped Al·Bl term (weight-low × V-low) is the
// dominant term here, NOT the QK split (QK-only 3x measures 27-40x).
// The 6-CALL split (MLA pattern: Al = alh + all_, Bl = blh + bll; keep
// alh·blh + alh·bll + all_·blh, drop only the ~2^-33 all_·bll cross) on
// BOTH GEMMs measures end-to-end worst err 4.2e-8-1.9e-7, worst err/bar
// 0.004-0.019, 0 bad cells across 5 shapes/seeds including both harness
// shapes (M=1024 ns=8 ws=256; M=5000 ns=4 ws=1024) and ws=512/ns=16
// variants. Measured full-kernel cross-check vs the fp32 baseline at the
// perf shape: worst err/bar 0.036, 0/640000 cells over.
//
// GEOMETRY PROBES (all 0 bad cells vs the CUDA-core baseline, structural
// threshold since these run plain tf32): M=1..2048 sweep including ws=1
// (self+sinks only), ws=M, ns=1/16, 64-row straddles (M=65/127/129/255/
// 257/511/1025) and window/sink boundary crossings. QK and PV fragment
// mappings separately unit-verified (/tmp/aws21/dbg_key.cu: 4096/4096 score
// cells exact; dbg_pv.cu: identity- and all-ones-weight tests exact).
//
// smem (floats): sQ 64*128 = 8192; sKV 64*128 = 8192 (K/V shared);
// sSc 64*64 = 4096; state 3*64 = 192 — total 20672 floats = 82,688 B
// (needs the >48KB opt-in; under the GB10's 99KB cap).
//
// PERFORMANCE (GB10, perf shape M=5000 d=128 ns=4 ws=1024, best of 5,
// under flock): shipped CUDA-core kernel 2.97-3.01 ms; tensor flash
// 0.82-0.84 ms — 3.6x, ~2.7 GFLOP of tensor work at ~3.3 TF effective.
// Stage split (/tmp/aws21/probe_stage.cu): staging+softmax floor 0.21 ms,
// PV mma marginal ~0.06 ms, QK mma marginal ~0.01 ms. Next levers (not
// taken): the thread-per-row softmax scan (64 of 512 threads active) —
// an 8-lane split with cross-octet reduction would target ~0.6 ms; and
// 128-row blocks would halve the staging traffic (45 MB vs 84 MB) but
// need the 2-fragment softmax/accumulator decode of the MHA geometry.
//
// GATE: d == 128 only (the perf shape width; the mma K-fragment staging
// assumes 128-wide rows). Every other shape delegates to the CUDA-core
// kernel in solution_common.cuh (aws_cuda_core_solve). sm_90/sm_100 keep
// the CUDA-core path for every shape (tf32 mma.sync is ptxas-rejected on
// sm_90; no H100/B200 on this box).
// =====================================================================================
#include "solution_common.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#define AWS_QROWS 64
#define AWS_KTILE 64
#define AWS_D 128

__device__ __forceinline__ float aws_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void aws_mma_tf32(float* d, const float* a, const float* b,
                                            const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// grid (ceil(M/64),), 512 threads. Requires d == 128. Out-of-range query
// rows stage as zeros (softmax state stays -inf/0 → no store); disallowed
// keys mask to -inf (exp → exactly 0 weight). Partial tiles at any M/ns/ws
// are therefore exact.
__global__ void __launch_bounds__(512)
aws_tensor_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                  const float* __restrict__ V, float* __restrict__ out, int M,
                  int ns, int ws, float scale) {
    extern __shared__ float smem[];
    float* sQ  = smem;                          // [64][128] query rows
    float* sKV = sQ + AWS_QROWS * AWS_D;        // [64][128] K tile, then V^T
    float* sSc = sKV + AWS_KTILE * AWS_D;       // [64][64] scores -> weights
    float* sM  = sSc + AWS_QROWS * AWS_KTILE;   // [64] running max
    float* sL  = sM + AWS_QROWS;                // [64] running sum
    float* sRs = sL + AWS_QROWS;                // [64] this-tile rescale

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * AWS_QROWS;
    const int wt = warp >> 2;                   // 16-row A tile 0..3
    const int kr = warp & 3;                    // key/dim role 0..3

    // ---- stage Q rows (zeros out of range) + init softmax state
    for (int idx = tid; idx < AWS_QROWS * AWS_D; idx += 512) {
        int r = idx / AWS_D, c = idx % AWS_D;
        int gi = row0 + r;
        float v = 0.f;
        if (gi < M) v = Q[(size_t)gi * AWS_D + c];
        sQ[r * AWS_D + c] = v;
    }
    for (int idx = tid; idx < AWS_QROWS; idx += 512) {
        sM[idx] = -CUDART_INF_F;
        sL[idx] = 0.f;
    }
    __syncthreads();

    // PV register accumulators (6-call split: main + 5 corrections): warp
    // (wt, kr) covers rows [wt*16, +16) x dims [kr*32, +32). All 64 keys of
    // each k-tile accumulate HERE, in one warp's registers.
    float pvc[6][4][4];
    #pragma unroll
    for (int c = 0; c < 6; c++)
        #pragma unroll
        for (int f = 0; f < 4; f++)
            #pragma unroll
            for (int e = 0; e < 4; e++) pvc[c][f][e] = 0.f;

    // Key-tile walk: phase 1 = sink tiles [0, ns), phase 2 = tiles over the
    // block-union window span [max(0,row0-ws+1), min(M-1,row0+63)].
    const int n_sink_tiles = (ns + AWS_KTILE - 1) / AWS_KTILE;
    int wlo = row0 - ws + 1;
    if (wlo < 0) wlo = 0;
    int whi = row0 + AWS_QROWS - 1;
    if (whi > M - 1) whi = M - 1;
    const int n_win_tiles = (whi - wlo + 1 + AWS_KTILE - 1) / AWS_KTILE;
    for (int tile = 0; tile < n_sink_tiles + n_win_tiles; tile++) {
        const bool sink_tile = tile < n_sink_tiles;
        int kbase, tn;
        if (sink_tile) {
            kbase = tile * AWS_KTILE;
            tn = ns - kbase;
            if (tn < 0) tn = 0;
            if (tn > AWS_KTILE) tn = AWS_KTILE;
        } else {
            kbase = wlo + (tile - n_sink_tiles) * AWS_KTILE;
            tn = whi + 1 - kbase;
            if (tn < 0) tn = 0;
            if (tn > AWS_KTILE) tn = AWS_KTILE;
        }
        // ---- stage K tile (rows = keys)
        for (int idx = tid; idx < AWS_KTILE * AWS_D; idx += 512) {
            int r = idx / AWS_D, c = idx % AWS_D;
            int pos = kbase + r;
            float v = 0.f;
            if (r < tn && pos < M) v = K[(size_t)pos * AWS_D + c];
            sKV[r * AWS_D + c] = v;
        }
        __syncthreads();

        // ---- QK phase: 6-call split. A reg r -> (row = g + 8*(r&1),
        // k = t + 4*(r>>1)); B row = key index. The 4x4 warp grid covers
        // the 64x64 score tile exactly once.
        {
            float cq[6][2][4];
            #pragma unroll
            for (int c = 0; c < 6; c++)
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int e = 0; e < 4; e++) cq[c][nh][e] = 0.f;
            #pragma unroll
            for (int ks = 0; ks < 16; ks++) {
                float a_raw[4], b_raw[2][2];
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    a_raw[r] = sQ[(wt * 16 + g + 8 * (r & 1)) * AWS_D +
                                  ks * 8 + t + 4 * (r >> 1)];
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    b_raw[nh][0] = sKV[(kr * 16 + nh * 8 + g) * AWS_D + ks * 8 + t];
                    b_raw[nh][1] = sKV[(kr * 16 + nh * 8 + g) * AWS_D + ks * 8 + t + 4];
                }
                // 6-call split: hi/lo + lo sub-split (only ~2^-33 cross dropped)
                float ah[4], al[4], alh[4], all_[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    ah[e] = aws_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e];
                    alh[e] = aws_to_tf32(al[e]); all_[e] = al[e] - alh[e];
                }
                float bh[2][2], bl[2][2], blh[2][2], bll[2][2];
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        bh[nh][e] = aws_to_tf32(b_raw[nh][e]);
                        bl[nh][e] = b_raw[nh][e] - bh[nh][e];
                        blh[nh][e] = aws_to_tf32(bl[nh][e]);
                        bll[nh][e] = bl[nh][e] - blh[nh][e];
                    }
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    aws_mma_tf32(cq[0][nh], ah, bh[nh], cq[0][nh]);
                    aws_mma_tf32(cq[1][nh], ah, bl[nh], cq[1][nh]);
                    aws_mma_tf32(cq[2][nh], al, bh[nh], cq[2][nh]);
                    aws_mma_tf32(cq[3][nh], alh, blh[nh], cq[3][nh]);
                    aws_mma_tf32(cq[4][nh], alh, bll[nh], cq[4][nh]);
                    aws_mma_tf32(cq[5][nh], all_, blh[nh], cq[5][nh]);
                }
            }
            #pragma unroll
            for (int nh = 0; nh < 2; nh++) {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    int row = wt * 16 + g + 8 * (e >> 1);
                    int kcol = kr * 16 + nh * 8 + 2 * t + (e & 1);
                    int gi = row0 + row;
                    int pos = kbase + kcol;
                    float v = (cq[0][nh][e] + cq[1][nh][e] + cq[2][nh][e] +
                               cq[3][nh][e] + cq[4][nh][e] + cq[5][nh][e]) * scale;
                    // exact per-cell rule on global indices; the window's
                    // s1end clip prevents re-counting the sink keys
                    bool allowed = false;
                    if (sink_tile) {
                        allowed = (pos < ns) && (gi < M) && (pos <= gi);
                    } else {
                        int s1end = ns < gi + 1 ? ns : gi + 1;
                        int wstart = gi - ws + 1;
                        if (wstart < s1end) wstart = s1end;
                        allowed = (gi < M) && (pos <= gi) && (pos >= wstart);
                    }
                    sSc[row * AWS_KTILE + kcol] = allowed ? v : -CUDART_INF_F;
                }
            }
        }
        __syncthreads();

        // ---- softmax update: thread per row over the full 64-col tile.
        // mn = max(m, max_k s); rs = exp(m - mn); L = L*rs + sum exp(s-mn);
        // weights overwrite scores in place (exp(s - mn), 0 for masked).
        for (int rr = tid; rr < AWS_QROWS; rr += 512) {
            float* sc = sSc + rr * AWS_KTILE;
            float m0 = sM[rr];
            float mx = m0;
            for (int kk = 0; kk < AWS_KTILE; kk++) mx = fmaxf(mx, sc[kk]);
            float sum = 0.f;
            for (int kk = 0; kk < AWS_KTILE; kk++) {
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
        // stage V^T into the shared K/V buffer and accumulate this tile.
        {
            float rs0 = sRs[wt * 16 + g];
            float rs1 = sRs[wt * 16 + g + 8];
            #pragma unroll
            for (int c = 0; c < 6; c++)
                #pragma unroll
                for (int f = 0; f < 4; f++) {
                    pvc[c][f][0] *= rs0; pvc[c][f][1] *= rs0;
                    pvc[c][f][2] *= rs1; pvc[c][f][3] *= rs1;
                }
        }
        __syncthreads();                        // K tile consumed; reuse buffer
        {
            // V^T: [dim][krow] so the mma B-fragment reads k from the fast
            // index
            for (int idx = tid; idx < AWS_KTILE * AWS_D; idx += 512) {
                int r = idx / AWS_D, c = idx % AWS_D;   // r = key row, c = dim
                int pos = kbase + r;
                float v = 0.f;
                if (r < tn && pos < M) v = V[(size_t)pos * AWS_D + c];
                sKV[c * AWS_KTILE + r] = v;
            }
        }
        __syncthreads();
        {
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4];
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    a_raw[r] = sSc[(wt * 16 + g + 8 * (r & 1)) * AWS_KTILE +
                                   ks * 8 + t + 4 * (r >> 1)];
                float ah[4], al[4], alh[4], all_[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    ah[e] = aws_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e];
                    alh[e] = aws_to_tf32(al[e]); all_[e] = al[e] - alh[e];
                }
                #pragma unroll
                for (int df = 0; df < 4; df++) {
                    int dim = kr * 32 + df * 8 + g;
                    float b_raw[2];
                    b_raw[0] = sKV[dim * AWS_KTILE + ks * 8 + t];
                    b_raw[1] = sKV[dim * AWS_KTILE + ks * 8 + t + 4];
                    float bh[2], bl[2], blh[2], bll[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        bh[e] = aws_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e];
                        blh[e] = aws_to_tf32(bl[e]); bll[e] = bl[e] - blh[e];
                    }
                    // weights are already the softmax-normalized numerators'
                    // exp form; masked cells are exactly 0 so disallowed keys
                    // contribute nothing regardless of the staged V
                    aws_mma_tf32(pvc[0][df], ah, bh, pvc[0][df]);
                    aws_mma_tf32(pvc[1][df], ah, bl, pvc[1][df]);
                    aws_mma_tf32(pvc[2][df], al, bh, pvc[2][df]);
                    aws_mma_tf32(pvc[3][df], alh, blh, pvc[3][df]);
                    aws_mma_tf32(pvc[4][df], alh, bll, pvc[4][df]);
                    aws_mma_tf32(pvc[5][df], all_, blh, pvc[5][df]);
                }
            }
        }
        __syncthreads();
    }

    // ---- merge the 6 split accumulators, store O = acc / L. Lane (g,t)
    // reg e holds cell (row = wt*16 + g + 8*(e>>1),
    // dim = kr*32 + df*8 + 2t + (e&1)).
    #pragma unroll
    for (int df = 0; df < 4; df++) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int row = wt * 16 + g + 8 * (e >> 1);
            int dim = kr * 32 + df * 8 + 2 * t + (e & 1);
            int gi = row0 + row;
            if (gi < M) {
                float L = sL[row];
                float acc = pvc[0][df][e] + pvc[1][df][e] + pvc[2][df][e] +
                            pvc[3][df][e] + pvc[4][df][e] + pvc[5][df][e];
                out[(size_t)gi * AWS_D + dim] = acc / L;
            }
        }
    }
}

// smem (floats): sQ 64*128 = 8192; sKV 64*128 = 8192 (K/V shared);
// sSc 64*64 = 4096; state 3*64 = 192 — total 20672 floats = 82,688 B
// (needs the >48KB opt-in; under the GB10's 99KB cap).
static bool aws_attr_done = false;
static void aws_tensor_launch(const float* Q, const float* K, const float* V,
                             float* out, int M, int ns, int ws) {
    const size_t smem_bytes = (size_t)(AWS_QROWS * AWS_D + AWS_KTILE * AWS_D +
                                      AWS_QROWS * AWS_KTILE + 3 * AWS_QROWS) * 4;
    if (!aws_attr_done) {
        cudaFuncSetAttribute(aws_tensor_kernel,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        aws_attr_done = true;
    }
    float scale = rsqrtf((float)AWS_D);
    dim3 grid((M + AWS_QROWS - 1) / AWS_QROWS);
    aws_tensor_kernel<<<grid, 512, smem_bytes>>>(Q, K, V, out, M, ns, ws, scale);
}

// sm_121 dispatch: 6-call 3xTF32 tensor flash for d == 128 (the perf
// shape's width); the shipped CUDA-core kernel for every other shape.
extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M,
                      int d, int num_sinks, int window_size) {
    if (d == AWS_D) {
        aws_tensor_launch(Q, K, V, output, M, num_sinks, window_size);
        cudaDeviceSynchronize();
        return;
    }
    aws_cuda_core_solve(Q, K, V, output, M, d, num_sinks, window_size);
}
