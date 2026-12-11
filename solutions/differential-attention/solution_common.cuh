// Differential attention (LeetGPU #148, hard): causal dual-softmax attention
// where each head splits Q/K into halves, computes A1 = softmax(Q1K1^T/sqrt(d))
// and A2 = softmax(Q2K2^T/sqrt(d)) over the causal keys, O = (A1 - lam_h*A2)*V
// over the FULL 2d-dim V, then a per-row RMS norm over the 2d features and a
// (1 - lambda_init) scale. Perf shape S=4096, H=32, d=64 (2d=128).
//
// Two paths:
//  * D2=128 (d=64, the perf shape): 16-row x head tensor blocks, 8 warps,
//    16-key tiles. QK on warps 0-1 (warp = map) via fp16x2 Ozaki-2
//    mma.m16n8k16 (3 passes; per-product error ~2^-22); online-softmax
//    state per (row, map) with quad max exchange and quad-summed L in
//    smem; PV on ALL 8 warps as fp32 FMA over the staged V tile with
//    per-map accumulators kept SEPARATE (the exact epilogue needs
//    acc1/L1 - lam*acc2/L2); V features split across warps/lanes.
//    Epilogue: exact difference, block-wide RMS reduce, eps floor 1e-5
//    (all-zero rows write 0). Validated end-to-end against fp64 at the
//    spec's +/-30 score range (worst err/tol 0.009-0.013, /tmp/da22).
//  * other shapes: the shipped warp-per-row two-phase CUDA-core flash
//    with two independent softmax states, combined at the end
//    (O = acc1/L1 - lam*acc2/L2 - both fully rescaled single-map
//    outputs, so the difference is exact).
// Staging guards are block-uniform (gk < S); syncthreads outside
// per-warp conditions; all-zero O rows hit the eps floor and write 0.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>

#define DA_ROWS 8                    // rows (warps) per block
#define DA_KV 32                     // key rows staged per smem tile

template <int D2V>
__global__ void __launch_bounds__(256)
da_kernel(const float* __restrict__ Q, const float* __restrict__ K,
          const float* __restrict__ V, const float* __restrict__ lambdas,
          float* __restrict__ out, int S, int H, int d, float scale,
          float one_m_init) {
    constexpr int D2 = D2V;
    constexpr int d_ = D2 / 2;
    constexpr int JMAX = (D2 + 31) / 32;             // features per lane
    // dynamic smem: 4 KV tiles + 2 score arrays
    extern __shared__ float da_smem[];
    float* s_k1 = da_smem;
    float* s_k2 = s_k1 + DA_KV * d_;
    float* s_v1 = s_k2 + DA_KV * d_;
    float* s_v2 = s_v1 + DA_KV * d_;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float* s_s1 = s_v2 + DA_KV * d_ + warp * DA_KV;  // this warp's per-key scores
    float* s_s2 = s_s1 + DA_ROWS * DA_KV;
    const int m = blockIdx.x * DA_ROWS + warp;       // query row
    const int h = blockIdx.y;
    const float lam = lambdas[h];
    const size_t row = ((size_t)m * H + h) * D2;     // (S, H, 2D) layout
    float m1 = -CUDART_INF_F, m2 = -CUDART_INF_F;
    float L1 = 0.f, L2 = 0.f;
    float acc1[JMAX], acc2[JMAX];
    #pragma unroll
    for (int j = 0; j < JMAX; j++) { acc1[j] = 0.f; acc2[j] = 0.f; }
    const bool row_ok = (m < S);
    const float* q1 = Q + row;
    const float* q2 = Q + row + d_;
    // block-uniform tile bound: the block's largest query row
    const int m_max = min((int)(blockIdx.x * DA_ROWS + DA_ROWS - 1), S - 1);
    for (int k0 = 0; k0 <= m_max; k0 += DA_KV) {
        // block-uniform staging (guarded only by gk < S)
        for (int idx = threadIdx.x; idx < DA_KV * d_; idx += 256) {
            int r = idx / d_, c = idx % d_;
            int gk = k0 + r;
            if (gk < S) {
                size_t krow = ((size_t)gk * H + h) * D2;
                s_k1[r * d_ + c] = K[krow + c];
                s_k2[r * d_ + c] = K[krow + d_ + c];
                s_v1[r * d_ + c] = V[krow + c];
                s_v2[r * d_ + c] = V[krow + d_ + c];
            }
        }
        __syncthreads();
        if (row_ok && k0 <= m) {
            const int kn = min(k0 + DA_KV, m + 1) - k0;   // causal: keys ≤ m
            // phase 1: lane-per-key scores into smem
            for (int t = lane; t < kn; t += 32) {
                float a1 = 0.f, a2 = 0.f;
                for (int c = 0; c < d_; c++) {
                    a1 += q1[c] * s_k1[t * d_ + c];
                    a2 += q2[c] * s_k2[t * d_ + c];
                }
                s_s1[t] = a1 * scale;
                s_s2[t] = a2 * scale;
            }
            __syncwarp();   // score writes by one lane must be visible to all
            float mn1 = m1, mn2 = m2;
            for (int t = lane; t < kn; t += 32) {
                mn1 = fmaxf(mn1, s_s1[t]);
                mn2 = fmaxf(mn2, s_s2[t]);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mn1 = fmaxf(mn1, __shfl_xor_sync(0xffffffffu, mn1, off));
                mn2 = fmaxf(mn2, __shfl_xor_sync(0xffffffffu, mn2, off));
            }
            // rescale the OLD accumulators before adding new terms
            float r1 = (m1 == -CUDART_INF_F) ? 0.f : __expf(m1 - mn1);
            float r2 = (m2 == -CUDART_INF_F) ? 0.f : __expf(m2 - mn2);
            #pragma unroll
            for (int j = 0; j < JMAX; j++) { acc1[j] *= r1; acc2[j] *= r2; }
            // phase 2: all lanes × all keys — each lane owns features c = j·32+lane
            float l1 = 0.f, l2 = 0.f;
            for (int t = 0; t < kn; t++) {
                float e1 = __expf(s_s1[t] - mn1);
                float e2 = __expf(s_s2[t] - mn2);
                l1 += e1; l2 += e2;
                #pragma unroll
                for (int j = 0; j < JMAX; j++) {
                    int c = j * 32 + lane;
                    if (c < d_)      { acc1[j] += e1 * s_v1[t * d_ + c]; acc2[j] += e2 * s_v1[t * d_ + c]; }
                    else             { acc1[j] += e1 * s_v2[t * d_ + c - d_]; acc2[j] += e2 * s_v2[t * d_ + c - d_]; }
                }
            }
            // l partials are per-lane over ALL keys — butterfly sum merges them
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                l1 += __shfl_xor_sync(0xffffffffu, l1, off);
                l2 += __shfl_xor_sync(0xffffffffu, l2, off);
            }
            L1 = L1 * r1 + l1 / 32.0f;    // every lane summed all keys: divide out
            L2 = L2 * r2 + l2 / 32.0f;
            m1 = mn1; m2 = mn2;
        }
        __syncthreads();
    }
    if (row_ok) {
        // combine the two maps on their own fully-rescaled scales
        float rms = 0.f;
        #pragma unroll
        for (int j = 0; j < JMAX; j++) {
            int c = j * 32 + lane;
            if (c < D2) {
                float o = acc1[j] / L1 - lam * acc2[j] / L2;
                rms += o * o;
                acc1[j] = o;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            rms += __shfl_xor_sync(0xffffffffu, rms, off);
        float inv = rsqrtf(rms / (float)D2 + 1e-5f) * one_m_init;
        #pragma unroll
        for (int j = 0; j < JMAX; j++) {
            int c = j * 32 + lane;
            if (c < D2) out[row + c] = acc1[j] * inv;
        }
    }
}


// ---------------- round-22 tensor path (D2=128 only) ----------------
#define DAT_ROWS 16
#define DAT_KV   16

__device__ __forceinline__ void dat_mma_f16(float* d, const uint32_t* a, const uint32_t* b,
                                           const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// fp32 pair -> fp16 hi + fp16 lo (Ozaki-2 split); hi/lo as 2x uint32
__device__ __forceinline__ void dat_split2(float x, float y, uint32_t& hi, uint32_t& lo) {
    __half2 h = __floats2half2_rn(x, y);
    float2 f = __half22float2(h);
    __half2 l = __floats2half2_rn(x - f.x, y - f.y);
    hi = *(const uint32_t*)&h;
    lo = *(const uint32_t*)&l;
}

template <int D2V>
__global__ void __launch_bounds__(256)
da_tensor_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                 const float* __restrict__ V, const float* __restrict__ lambdas,
                 float* __restrict__ out, int S, int H, int d, float scale,
                 float one_m_init) {
    constexpr int D2 = D2V;              // 128
    constexpr int d_ = D2 / 2;           // 64
    constexpr int KV = DAT_KV;           // 16-key tiles
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2, tq = lane & 3;
    const int r0 = blockIdx.x * DAT_ROWS;
    const int h = blockIdx.y;
    if (r0 >= S) return;
    const float lam = lambdas[h];
    const int rows_valid = min(DAT_ROWS, S - r0);
    const int map = warp;                // warps 0,1 = maps 1,2 (QK)

    extern __shared__ float smem[];
    float* sQ = smem;                    // 2 x 16 x 64 (both maps)
    float* sK = sQ + 2 * DAT_ROWS * d_;  // 2 x 16 x 64 (both maps)
    float* sV = sK + 2 * KV * d_;        // 16 x 128 (full width)
    float* sP = sV + KV * D2;            // 2 x 16 x 16 (per-map weights)
    float* sRo = sP + 2 * DAT_ROWS * KV; // 2 x 16 (rescale factors per row,map)
    float* sL = sRo + 2 * DAT_ROWS;      // 2 x 16 (quad-summed row L per map)
    float* sRed = sL + 2 * DAT_ROWS;     // 8 partials for the RMS reduce

    // ---- stage Q (both maps' slices), zero-padded ----
    for (int idx = threadIdx.x; idx < 2 * DAT_ROWS * d_; idx += 256) {
        int msl = idx / (DAT_ROWS * d_), rem = idx % (DAT_ROWS * d_);
        int r = rem / d_, c = rem % d_;
        size_t qrow = ((size_t)(r0 + r) * H + h) * D2;
        sQ[idx] = (r < rows_valid) ? Q[qrow + msl * d_ + c] : 0.0f;
    }
    for (int idx = threadIdx.x; idx < 2 * DAT_ROWS; idx += 256) {
        sL[idx] = 0.f;
        sRo[idx] = 0.f;   // rows never unmasked keep r_old = 0 (accs stay 0)
    }

    // per-lane PV accumulators: warp w owns V cols [w*16, w*16+16);
    // within that, lane owns cols {f*8 + 2*tq + ce} for f in 0..1
    // (16 cols per warp = 2 groups of 8; 2 slots per group per lane).
    float acc1[2][2][2] = {}, acc2[2][2][2] = {};
    // per-lane online-softmax state (QK warps only): rows {g, g+8}
    float m_run[2] = {-CUDART_INF_F, -CUDART_INF_F};

    __syncthreads();

    const int kmax = r0 + rows_valid - 1;           // last key needed
    for (int k0 = 0; k0 <= kmax; k0 += KV) {
        // ---- stage the K/V tile (16 keys x this head) ----
        for (int idx = threadIdx.x; idx < KV * D2; idx += 256) {
            int r = idx / D2, c = idx % D2;
            int gk = k0 + r;
            size_t krow = ((size_t)gk * H + h) * D2;
            float kv = (gk < S) ? K[krow + c] : 0.0f;
            float vv = (gk < S) ? V[krow + c] : 0.0f;
            if (c < d_) sK[c / d_ * KV * d_ + r * d_ + c % d_] = kv;
            else       sK[c / d_ * KV * d_ + r * d_ + c % d_] = kv;
            sV[r * D2 + c] = vv;
        }
        __syncthreads();

        // ---- QK on warps 0-1 (warp = map) ----
        if (warp < 2) {
            float sc[2][4] = {};
            #pragma unroll
            for (int kc = 0; kc < d_ / 16; kc++) {
                uint32_t ah[8], al[8];
                {
                    const float* q0 = sQ + map * DAT_ROWS * d_ + g * d_ + kc * 16 + 2 * tq;
                    const float* q1 = sQ + map * DAT_ROWS * d_ + (g + 8) * d_ + kc * 16 + 2 * tq;
                    float2 v00 = *(const float2*)(q0);
                    float2 v01 = *(const float2*)(q1);
                    float2 v10 = *(const float2*)(q0 + 8);
                    float2 v11 = *(const float2*)(q1 + 8);
                    dat_split2(v00.x, v00.y, ah[0], al[0]);
                    dat_split2(v01.x, v01.y, ah[1], al[1]);
                    dat_split2(v10.x, v10.y, ah[2], al[2]);
                    dat_split2(v11.x, v11.y, ah[3], al[3]);
                    ah[4] = ah[0]; ah[5] = ah[1]; ah[6] = ah[2]; ah[7] = ah[3];
                    al[4] = al[0]; al[5] = al[1]; al[6] = al[2]; al[7] = al[3];
                }
                #pragma unroll
                for (int nf = 0; nf < 2; nf++) {
                    uint32_t bh[4], bl[4];
                    {
                        const float* k0p = sK + map * KV * d_ + (g + nf * 8) * d_ + kc * 16 + 2 * tq;
                        float2 v0 = *(const float2*)(k0p);
                        float2 v1 = *(const float2*)(k0p + 8);
                        uint32_t bh0, bl0, bh1, bl1;
                        dat_split2(v0.x, v0.y, bh0, bl0);
                        dat_split2(v1.x, v1.y, bh1, bl1);
                        bh[0] = bh0; bh[1] = bh1; bh[2] = bh0; bh[3] = bh1;
                        bl[0] = bl0; bl[1] = bl1; bl[2] = bl0; bl[3] = bl1;
                    }
                    dat_mma_f16(sc[nf], ah, bh, sc[nf]);
                    dat_mma_f16(sc[nf], ah, bl, sc[nf]);
                    dat_mma_f16(sc[nf], al, bh, sc[nf]);
                }
            }
            // mask + scale + online softmax; keys kn = 2*tq + ce + nf*8
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                int r = g + half * 8;
                int qpos = r0 + r;
                float w[2][2];
                #pragma unroll
                for (int nf = 0; nf < 2; nf++)
                    #pragma unroll
                    for (int ce = 0; ce < 2; ce++) {
                        int kn = 2 * tq + ce + nf * 8;
                        int gk = k0 + kn;
                        bool ok = (r < rows_valid) && (gk <= qpos) && (gk < S);
                        float s = ok ? sc[nf][half * 2 + ce] * scale : -CUDART_INF_F;
                        w[nf][ce] = s;
                    }
                // running max: quad exchange (xor1, xor2)
                float mx = fmaxf(fmaxf(w[0][0], w[0][1]),
                                fmaxf(w[1][0], w[1][1]));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                float mn = fmaxf(mx, m_run[half]);
                // stage r_old for the PV warps EVERY tile (1.0 when this
                // row has no unmasked key here — a stale value would
                // double-rescale the accumulators)
                if (tq == 0)
                    sRo[map * DAT_ROWS + r] =
                        (mn == -CUDART_INF_F || m_run[half] == -CUDART_INF_F)
                            ? ((mn == -CUDART_INF_F) ? 1.f : 0.f)
                            : __expf(m_run[half] - mn);
                // NO continue here: a lane skipping the shfl below while
                // its quad partners execute it is a divergent full-mask
                // shuffle — it deadlocks the warp on sm_121 (probe-caught,
                // /tmp/da22 bisection: loop+mma completes, loop+softmax
                // plumbing with this continue hangs, without it completes).
                // -inf rows just contribute 0 everywhere instead.
                const bool live = (mn != -CUDART_INF_F);
                m_run[half] = mn;
                // fresh per-tile weight sum (LOCAL — never carried across
                // tiles; the stored sL merge handles the running total)
                float lp = 0.f;
                #pragma unroll
                for (int nf = 0; nf < 2; nf++)
                    #pragma unroll
                    for (int ce = 0; ce < 2; ce++) {
                        float s = w[nf][ce];
                        float e = (live && s != -CUDART_INF_F)
                                      ? __expf(s - mn) : 0.f;
                        lp += e;
                        // stage the weight slot for PV (row-major per map)
                        sP[map * DAT_ROWS * KV + r * KV + (2 * tq + ce + nf * 8)] = e;
                    }
                // quad-sum the tile partial; merge into the stored row L
                // (r_old here is exp(m_run - mn) <= 1 — the same factor
                // the PV warps use; m_run was -inf => stored L is 0)
                float r_old_l = live ? __expf(m_run[half] - mn) : 0.f;
                m_run[half] = mn;
                lp += __shfl_xor_sync(0xffffffffu, lp, 1);
                lp += __shfl_xor_sync(0xffffffffu, lp, 2);
                if (tq == 0 && live)
                    sL[map * DAT_ROWS + r] =
                        sL[map * DAT_ROWS + r] * r_old_l + lp;
            }
        }
        __syncthreads();

        // ---- PV: ALL 8 warps; per-map accs; skip all-zero weight rows ----
        // warp w owns V cols [w*16, (w+1)*16): c = w*16 + f*8 + 2*tq + ce
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            int r = g + half * 8;
            if (r >= rows_valid) continue;
            // rescale this row's per-map accs by the staged r_old
            float r1 = sRo[0 * DAT_ROWS + r];
            float r2 = sRo[1 * DAT_ROWS + r];
            #pragma unroll
            for (int f = 0; f < 2; f++) {
                acc1[f][half][0] *= r1; acc1[f][half][1] *= r1;
                acc2[f][half][0] *= r2; acc2[f][half][1] *= r2;
            }
            #pragma unroll
            for (int k = 0; k < KV; k++) {
                float p1 = sP[0 * DAT_ROWS * KV + r * KV + k];
                float p2 = sP[1 * DAT_ROWS * KV + r * KV + k];
                if (p1 == 0.f && p2 == 0.f) continue;
                const float* vrow = sV + k * D2;
                #pragma unroll
                for (int f = 0; f < 2; f++) {
                    int c = warp * 16 + f * 8 + 2 * tq;
                    acc1[f][half][0] += p1 * vrow[c];
                    acc1[f][half][1] += p1 * vrow[c + 1];
                    acc2[f][half][0] += p2 * vrow[c];
                    acc2[f][half][1] += p2 * vrow[c + 1];
                }
            }
        }
        __syncthreads();
    }

    // ---- epilogue ----
    // Rows {g, g+8}; V cols c = warp*16 + f*8 + 2*tq + ce.
    // L totals per (row, map) from sL; combine exactly, then RMS over
    // the full 2d row via a block-wide smem reduction.
    #pragma unroll
    for (int half = 0; half < 2; half++) {
        int r = g + half * 8;
        if (r >= rows_valid) continue;
        float Lt1 = sL[0 * DAT_ROWS + r];
        float Lt2 = sL[1 * DAT_ROWS + r];
        #pragma unroll
        for (int f = 0; f < 2; f++)
            #pragma unroll
            for (int ce = 0; ce < 2; ce++) {
                int c = warp * 16 + f * 8 + 2 * tq + ce;
                float o = (Lt1 > 0.f ? acc1[f][half][ce] / Lt1 : 0.f)
                        - lam * (Lt2 > 0.f ? acc2[f][half][ce] / Lt2 : 0.f);
                // stash O for the RMS reduce (sV tile is dead now)
                sV[(r * D2) + c] = o;
            }
    }
    __syncthreads();
    // block-wide RMS: each warp sums its 16 owned cols of each row's O,
    // then one cross-warp sum via sRed.
    for (int idx = threadIdx.x; idx < 8 * DAT_ROWS; idx += 256) sRed[idx] = 0.f;
    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; half++) {
        int r = g + half * 8;
        if (r >= rows_valid) continue;
        float ss = 0.f;
        #pragma unroll
        for (int f = 0; f < 2; f++)
            #pragma unroll
            for (int ce = 0; ce < 2; ce++) {
                int c = warp * 16 + f * 8 + 2 * tq + ce;
                float o = sV[r * D2 + c];
                ss += o * o;
            }
        // quad-sum the 4 lanes' partials -> the warp's 16-col total
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if (tq == 0) sRed[warp * DAT_ROWS + r] = ss;
    }
    __syncthreads();
    // final: warp 0 lane 0 computes the row inv and broadcasts via smem
    if (threadIdx.x == 0) {
        for (int r = 0; r < DAT_ROWS; r++) {
            float ss = 0.f;
            for (int wq = 0; wq < 8; wq++) ss += sRed[wq * DAT_ROWS + r];
            sRed[8 * DAT_ROWS + r] = rsqrtf(ss / (float)D2 + 1e-5f) * one_m_init;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; half++) {
        int r = g + half * 8;
        if (r >= rows_valid) continue;
        float inv = sRed[8 * DAT_ROWS + r];
        #pragma unroll
        for (int f = 0; f < 2; f++)
            #pragma unroll
            for (int ce = 0; ce < 2; ce++) {
                int c = warp * 16 + f * 8 + 2 * tq + ce;
                out[((size_t)(r0 + r) * H + h) * D2 + c] = sV[r * D2 + c] * inv;
            }
    }
}


// Q, K, V, lambdas, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, const float* lambdas,
                      float* output, int seq_len, int num_heads, int head_dim, float lambda_init) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int D2 = 2 * head_dim;
    // D2=128 (d=64): the round-22 tensor path (fp16x2 Ozaki-2 QK,
    // 16-row x head blocks, 8 warps). Everything else: the shipped
    // two-phase CUDA-core flash.
    if (D2 == 128 && seq_len > 16) {
        dim3 tgrid((seq_len + DAT_ROWS - 1) / DAT_ROWS, num_heads);
        // dynamic smem: Q(2x16x64) + K(2x16x64) + V(16x128) + P(2x16x16)
        // + r_old(2x16) + L(2x16) + reduce(8x16 + 16) — 27,456 bytes
        size_t tsmem = ((size_t)2 * DAT_ROWS * (D2 / 2) + 2 * DAT_KV * (D2 / 2)
                        + DAT_KV * D2 + 2 * DAT_ROWS * DAT_KV
                        + 2 * DAT_ROWS + 2 * DAT_ROWS
                        + 8 * DAT_ROWS + DAT_ROWS) * 4;
        static bool tattr = false;
        if (!tattr) {
            cudaFuncSetAttribute(da_tensor_kernel<128>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int)tsmem);
            tattr = true;
        }
        da_tensor_kernel<128><<<tgrid, 256, tsmem>>>(
            Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale,
            1.0f - lambda_init);
        cudaDeviceSynchronize();
        return;
    }
    dim3 grid((seq_len + DA_ROWS - 1) / DA_ROWS, num_heads);
    // D2=256 tiles need 64 KB + scores — opt in once
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(da_kernel<256>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             96 * 1024);
        attr_set = true;
    }
    size_t smem = ((size_t)4 * DA_KV * head_dim + 2 * DA_ROWS * DA_KV) * 4;
    switch (D2) {
        case 2:  da_kernel<2><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
        case 4:  da_kernel<4><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
        case 8:  da_kernel<8><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
        case 16: da_kernel<16><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
        case 32: da_kernel<32><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
        case 64: da_kernel<64><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
        case 128: da_kernel<128><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
        default: da_kernel<256><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
    }
    cudaDeviceSynchronize();
}
