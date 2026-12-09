// =====================================================================================
// multi-head-attention (LeetGPU #12, hard) — GB10 (sm_121) variant.
//
// ROUND-21 TENSOR PATH — 3xTF32 mma.sync m16n8k8 fused flash for dk=64 (the
// perf shape's head width: N=1024, d_model=1024, h=16). The shipped kernel
// ran the per-head flash warp-per-row at 0.42 TF; the two GEMMs of the flash
// loop (QK^T and W·V) are tensor-core work. Fused restructure: ONE launch
// with grid (ceil(N/128), h) covers every (row-block, head) pair — the
// per-head host loop and the per-row K/V re-streaming both disappear.
//
// Geometry (probe-validated on this hardware, /tmp/mha21/dbg*.cu):
// 128 query rows per block, 16 warps/512 threads, KTILE=64 keys per inner
// tile. Warp decode: trow = warp>>2 owns rows [trow*32, +32) (TWO 16-row
// m-fragments); kr = warp&3 owns keys [kr*16, +16) in the QK phase and
// dims [kr*16, +16) in the PV phase (two 8-dim n-windows). The 4x4 warp
// grid tiles the 128x64 score tile exactly once — no duplicated work, and
// every PV accumulator lives whole in one warp's registers (the
// multi-head-cross-attention KTILE=64 lesson).
//
// Phases per key tile: stage K (64x64); QK mma (2 mf x 2 nh x 8 ks x 3 =
// 96 mma/warp) with the out-of-range-key -inf mask in the store epilogue;
// ONLINE SOFTMAX with a 4-lane-per-row split (each of 128 rows gets 4
// lanes x 16 cols, xor-1/2 tree combine — the shuffle tree is UNIFORM
// across the warp with only the loads/stores gated; a divergent full-mask
// shuffle deadlocks at small N, probe-caught at N=1); rescale PV
// accumulators; restage V^T (dim-major) into the shared K/V buffer; PV mma
// (2 mf x 2 df x 8 ks x 3 = 96 mma/warp). K and V tiles share one smem
// buffer; the score tile is overwritten in place by exp weights.
//
// ACCURACY (tolerance gate): harness bar 1e-3 + 1e-3*|ref| against a
// double reference. Host probe (/tmp/mha21/probe_tol_dk64.cpp, harness
// input distribution, dk=64, N=1024): plain tf32 QK leaves worst raw score
// error 3.1e-2 — the end-to-end softmax simulation puts worst |dout|/bar
// at 0.33x, i.e. margin exists but is seed-dependent and thin. 3xTF32
// split-precision (hi = tf32(x), lo = x - hi; C = Ah*Bh + Ah*Bl + Al*Bh)
// measures 7.3e-6 raw, end-to-end 0.000x — orders under the bar. PV uses
// the same 3x split on (weights, V). Full-kernel probes vs the exact
// double reference: 0 bad cells at N=1/33/64/65/96/127/128/129/255/256
// and the perf shape (worst |err|/bar 1.5e-4), plus dk=64 generality
// shapes (N=32 dm=128 h=2, N=96 dm=640 h=10). Partial tiles are exact by
// zero-staging + -inf masking.
//
// smem (floats): sQ 128*64 = 8192; sKV 64*64 = 4096 (K/V shared); sSc
// 128*64 = 8192; state 3*128 = 384 — total 20864 floats = 83,456 B
// (needs the >48KB opt-in; under the GB10's 99KB cap).
//
// GATE: dk == 64 only. Every other shape (odd dk, dk<64, dk>128 wide-head)
// delegates to the CUDA-core kernels in solution_common.cuh
// (mha_cuda_core_solve). sm_90/sm_100 keep the CUDA-core kernels entirely
// (mma.sync tf32 PTX is ptxas-rejected on sm_90; no H100/B200 on this box).
// =====================================================================================
#include "solution_common.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#define MHA21_QROWS 128
#define MHA21_KTILE 64
#define MHA21_D 64

__device__ __forceinline__ float mha21_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mha21_mma_tf32(float* d, const float* a, const float* b,
                                              const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// grid (ceil(N/128), h), 512 threads. Requires dk == 64 (column slice at
// head*64 of rows strided by d_model). Out-of-range query rows stage as
// zeros (their softmax state never updates, no store); out-of-range keys
// mask to -inf (exp -> exactly 0 weight).
__global__ void __launch_bounds__(512)
mha21_tensor_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                    const float* __restrict__ V, float* __restrict__ out,
                    int N, int d_model, float scale) {
    extern __shared__ float smem[];
    float* sQ  = smem;                          // [128][64] query rows
    float* sKV = sQ + MHA21_QROWS * MHA21_D;    // [64][64] K tile, then V^T
    float* sSc = sKV + MHA21_KTILE * MHA21_D;   // [128][64] scores -> weights
    float* sM  = sSc + MHA21_QROWS * MHA21_KTILE;  // [128] running max
    float* sL  = sM + MHA21_QROWS;                 // [128] running sum
    float* sRs = sL + MHA21_QROWS;                 // [128] this-tile rescale

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int hoff = blockIdx.y * MHA21_D;
    const int row0 = blockIdx.x * MHA21_QROWS;
    const int trow = warp >> 2;    // 32-row band (2 m-fragments)
    const int role = warp & 3;     // QK key chunk / PV dim chunk

    // ---- stage Q rows (zeros out of range) + init softmax state
    for (int idx = tid; idx < MHA21_QROWS * MHA21_D; idx += 512) {
        int r = idx / MHA21_D, c = idx % MHA21_D;
        int gi = row0 + r;
        float v = 0.f;
        if (gi < N) v = Q[(size_t)gi * d_model + hoff + c];
        sQ[r * MHA21_D + c] = v;
    }
    for (int idx = tid; idx < MHA21_QROWS; idx += 512) {
        sM[idx] = -CUDART_INF_F;
        sL[idx] = 0.f;
    }
    __syncthreads();

    // PV register accumulators: warp (trow, role) covers rows [trow*32,+32)
    // x dims [role*16, +16) — 2 mf x 2 df fragments of 8 x 3 (3xTF32).
    // All 64 keys of each k-tile accumulate HERE, in one warp's registers.
    float pvm[2][2][4], pv1[2][2][4], pv2[2][2][4];
    #pragma unroll
    for (int mf = 0; mf < 2; mf++)
        #pragma unroll
        for (int f = 0; f < 2; f++)
            #pragma unroll
            for (int e = 0; e < 4; e++) { pvm[mf][f][e] = 0.f; pv1[mf][f][e] = 0.f; pv2[mf][f][e] = 0.f; }

    for (int k0 = 0; k0 < N; k0 += MHA21_KTILE) {
        const int tn = min(MHA21_KTILE, N - k0);
        // ---- stage K tile (rows = keys, cols = this head's 64-col slice)
        for (int idx = tid; idx < MHA21_KTILE * MHA21_D; idx += 512) {
            int r = idx / MHA21_D, c = idx % MHA21_D;
            int pos = k0 + r;
            float v = 0.f;
            if (r < tn) v = K[(size_t)pos * d_model + hoff + c];
            sKV[r * MHA21_D + c] = v;
        }
        __syncthreads();

        // ---- QK phase: warp (trow, role) covers rows [trow*32, +32) x
        // keys [role*16, +16) — 2 mf x 2 n-windows of 8 x 8 ks x 3.
        {
            float cm[2][2][4], c1[2][2][4], c2[2][2][4];
            #pragma unroll
            for (int mf = 0; mf < 2; mf++)
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int e = 0; e < 4; e++) { cm[mf][nh][e] = 0.f; c1[mf][nh][e] = 0.f; c2[mf][nh][e] = 0.f; }
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[2][4], b_raw[2][2];
                #pragma unroll
                for (int mf = 0; mf < 2; mf++)
                    #pragma unroll
                    for (int r = 0; r < 4; r++)
                        a_raw[mf][r] = sQ[(trow * 32 + mf * 16 + g + 8 * (r & 1)) * MHA21_D +
                                          ks * 8 + t + 4 * (r >> 1)];
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    b_raw[nh][0] = sKV[(role * 16 + nh * 8 + g) * MHA21_D + ks * 8 + t];
                    b_raw[nh][1] = sKV[(role * 16 + nh * 8 + g) * MHA21_D + ks * 8 + t + 4];
                }
                float ah[2][4], al[2][4], bh[2][2], bl[2][2];
                #pragma unroll
                for (int mf = 0; mf < 2; mf++)
                    #pragma unroll
                    for (int e = 0; e < 4; e++) { ah[mf][e] = mha21_to_tf32(a_raw[mf][e]); al[mf][e] = a_raw[mf][e] - ah[mf][e]; }
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int e = 0; e < 2; e++) { bh[nh][e] = mha21_to_tf32(b_raw[nh][e]); bl[nh][e] = b_raw[nh][e] - bh[nh][e]; }
                #pragma unroll
                for (int mf = 0; mf < 2; mf++)
                    #pragma unroll
                    for (int nh = 0; nh < 2; nh++) {
                        mha21_mma_tf32(cm[mf][nh], ah[mf], bh[nh], cm[mf][nh]);
                        mha21_mma_tf32(c1[mf][nh], ah[mf], bl[nh], c1[mf][nh]);
                        mha21_mma_tf32(c2[mf][nh], al[mf], bh[nh], c2[mf][nh]);
                    }
            }
            #pragma unroll
            for (int mf = 0; mf < 2; mf++) {
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        int row = trow * 32 + mf * 16 + g + 8 * (e >> 1);
                        int kcol = role * 16 + nh * 8 + 2 * t + (e & 1);
                        float v = (cm[mf][nh][e] + c1[mf][nh][e] + c2[mf][nh][e]) * scale;
                        sSc[row * MHA21_KTILE + kcol] =
                            (k0 + kcol < N) ? v : -CUDART_INF_F;
                    }
                }
            }
        }
        __syncthreads();

        // ---- online softmax update, 4 lanes per row (each row's 64 cols
        // split as 4 x 16; xor-1/2 tree combine). The shuffle tree is
        // UNIFORM across the warp — only loads/stores are gated by gi < N
        // (a divergent full-mask shuffle deadlocks at small N, probe-caught
        // at N=1). mn = max(m, max_k s); rs = exp(m - mn);
        // L = L*rs + sum exp(s - mn); weights overwrite scores in place.
        {
            const int gl = lane >> 2;
            const int sub = lane & 3;
            const int rr = warp * 8 + gl;
            int gi = row0 + rr;
            float* sc = sSc + rr * MHA21_KTILE + sub * 16;
            float m0 = sM[rr];
            float mx = m0;
            for (int kk = 0; kk < 16; kk++) mx = fmaxf(mx, sc[kk]);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            float sum = 0.f;
            if (gi < N) {
                for (int kk = 0; kk < 16; kk++) {
                    float e = (sc[kk] == -CUDART_INF_F) ? 0.f : __expf(sc[kk] - mx);
                    sc[kk] = e;
                    sum += e;
                }
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            float rs = (m0 == -CUDART_INF_F) ? 0.f : __expf(m0 - mx);
            if (gi < N && sub == 0) {
                sM[rr] = mx;
                sL[rr] = sL[rr] * rs + sum;
                sRs[rr] = rs;
            }
        }
        __syncthreads();

        // ---- rescale PV accumulators for the rows this lane holds, then
        // restage V^T into the shared K/V buffer and accumulate this tile.
        {
            #pragma unroll
            for (int mf = 0; mf < 2; mf++) {
                float rs0 = sRs[trow * 32 + mf * 16 + g];
                float rs1 = sRs[trow * 32 + mf * 16 + g + 8];
                #pragma unroll
                for (int f = 0; f < 2; f++) {
                    pvm[mf][f][0] *= rs0; pvm[mf][f][1] *= rs0; pvm[mf][f][2] *= rs1; pvm[mf][f][3] *= rs1;
                    pv1[mf][f][0] *= rs0; pv1[mf][f][1] *= rs0; pv1[mf][f][2] *= rs1; pv1[mf][f][3] *= rs1;
                    pv2[mf][f][0] *= rs0; pv2[mf][f][1] *= rs0; pv2[mf][f][2] *= rs1; pv2[mf][f][3] *= rs1;
                }
            }
        }
        __syncthreads();                    // K tile consumed; reuse buffer
        {
            // V^T: [dim][krow], k in the fast index (probe-validated)
            for (int idx = tid; idx < MHA21_KTILE * MHA21_D; idx += 512) {
                int r = idx / MHA21_D, c = idx % MHA21_D;
                int pos = k0 + r;
                float v = 0.f;
                if (r < tn) v = V[(size_t)pos * d_model + hoff + c];
                sKV[c * MHA21_KTILE + r] = v;
            }
        }
        __syncthreads();
        {
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[2][4];
                #pragma unroll
                for (int mf = 0; mf < 2; mf++)
                    #pragma unroll
                    for (int r = 0; r < 4; r++)
                        a_raw[mf][r] = sSc[(trow * 32 + mf * 16 + g + 8 * (r & 1)) * MHA21_KTILE +
                                           ks * 8 + t + 4 * (r >> 1)];
                float ah[2][4], al[2][4];
                #pragma unroll
                for (int mf = 0; mf < 2; mf++)
                    #pragma unroll
                    for (int e = 0; e < 4; e++) { ah[mf][e] = mha21_to_tf32(a_raw[mf][e]); al[mf][e] = a_raw[mf][e] - ah[mf][e]; }
                #pragma unroll
                for (int df = 0; df < 2; df++) {
                    int dim = role * 16 + df * 8 + g;
                    float b_raw[2];
                    b_raw[0] = sKV[dim * MHA21_KTILE + ks * 8 + t];
                    b_raw[1] = sKV[dim * MHA21_KTILE + ks * 8 + t + 4];
                    float bh[2], bl[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) { bh[e] = mha21_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e]; }
                    #pragma unroll
                    for (int mf = 0; mf < 2; mf++) {
                        mha21_mma_tf32(pvm[mf][df], ah[mf], bh, pvm[mf][df]);
                        mha21_mma_tf32(pv1[mf][df], ah[mf], bl, pv1[mf][df]);
                        mha21_mma_tf32(pv2[mf][df], al[mf], bh, pv2[mf][df]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // ---- merge corrections, store O = acc / L. Lane (g,t) reg e of (mf,df)
    // holds cell (row = trow*32 + mf*16 + g + 8*(e>>1),
    //             dim = role*16 + df*8 + 2t + (e&1)).
    {
        #pragma unroll
        for (int mf = 0; mf < 2; mf++) {
            #pragma unroll
            for (int df = 0; df < 2; df++) {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    int row = trow * 32 + mf * 16 + g + 8 * (e >> 1);
                    int dim = role * 16 + df * 8 + 2 * t + (e & 1);
                    int gi = row0 + row;
                    if (gi < N) {
                        float L = sL[row];
                        float acc = pvm[mf][df][e] + pv1[mf][df][e] + pv2[mf][df][e];
                        out[(size_t)gi * d_model + hoff + dim] = acc / L;
                    }
                }
            }
        }
    }
}

// smem (floats): sQ 128*64 = 8192; sKV 64*64 = 4096; sSc 128*64 = 8192;
// state 3*128 = 384 — total 20864 floats = 83,456 B (needs the >48KB
// opt-in; under the GB10's 99KB cap).
static bool mha21_attr_done = false;
static void mha21_tensor_solve(const float* Q, const float* K, const float* V,
                              float* output, int N, int d_model, int h) {
    const size_t smem_bytes = (size_t)(MHA21_QROWS * MHA21_D +
                                      MHA21_KTILE * MHA21_D +
                                      MHA21_QROWS * MHA21_KTILE +
                                      3 * MHA21_QROWS) * 4;
    if (!mha21_attr_done) {
        cudaFuncSetAttribute(mha21_tensor_kernel,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        mha21_attr_done = true;
    }
    float scale = rsqrtf((float)MHA21_D);
    dim3 grid((N + MHA21_QROWS - 1) / MHA21_QROWS, h);
    mha21_tensor_kernel<<<grid, 512, smem_bytes>>>(Q, K, V, output, N, d_model, scale);
    cudaDeviceSynchronize();
}

// sm_121 dispatch: 3xTF32 tensor flash for dk == 64 (the perf shape's head
// width; partial tiles are exact by zero-staging + -inf masking — probe-
// verified at the edge shapes), shipped CUDA-core kernels for everything
// else (odd dk, dk<64, dk>128 wide-head).
extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int N,
                      int d_model, int h) {
    int dk = d_model / h;
    if (dk == 64) {
        mha21_tensor_solve(Q, K, V, output, N, d_model, h);
        return;
    }
    mha_cuda_core_solve(Q, K, V, output, N, d_model, h);
}
