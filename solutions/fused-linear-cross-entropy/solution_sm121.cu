// =====================================================================================
// fused-linear-cross-entropy (LeetGPU #129, hard) — GB10 (sm_121) variant.
// loss[0] = mean_i(logsumexp_i - z[i, target[i]]), z = X W^T (N x D, V x D).
// Perf shape N=4096, D=1024, V=32768 — 275 GFLOP of matmul, logits never
// materialized.
//
// ROUND-18 TENSOR PATH — 3xTF32 mma.sync m16n8k8 for the logits GEMM with a
// two-kernel split that keeps the softmax/CE math exact fp32:
//   1. tensor kernel: one 128x128 z-tile per block (2-stage cp.async
//      pipeline, BK=32, Hilbert tile order), folded at the END of the block
//      into per-(row, v-chunk) PARTIALS (chunk max m_c + chunk exp-sum L_c)
//      — no online softmax state lives across k-blocks, so the mma loop runs
//      at the pure-GEMM rate. The target logit is captured by the one lane
//      whose fold slab contains it.
//   2. merge kernel: one thread per row runs the exact fp32 online LSE over
//      the VC chunk partials (m* = max_c m_c; lse = m* + log sum L_c e^{m_c-m*})
//      and emits lse - z_target.
//   3. reduce kernel: double-precision sum of the per-row losses / N (the
//      shipped baseline's kernel, kept verbatim).
//
// ACCURACY: the harness checks the final scalar at 1e-3 + 1e-3*|want| against
// a double reference. Plain tf32 products measure 4.9e-3 abs error on a
// D=1024 dot — over the bar before the LSE even sees it. 3xTF32
// (hi = tf32(x), lo = x - hi; Ah*Bh + Ah*Bl + Al*Bh, the matrix-
// multiplication T52 scheme) measures 1.7e-5 on the same dots — the same
// class as the shipped fp32-sequential kernel's own 2.5e-5 accumulation
// noise (measured, /tmp probes 2026-12-08), and the mean-over-rows LSE
// contraction is benign (first-order, no amplification chain like
// fused-moe-swiglu's). Gate: PASS by probe and by end-to-end harness run.
//
// STRUCTURE (the matrix-multiplication kernel adapted): 128x128 tile,
// 256 threads (8 warps, one 16-row band each, 16 m16n8 column fragments),
// BK=32 k-block, 2-stage cp.async pipeline (2*(128*32 + 128*40)*4 = 72 KB
// — under the GB10's 99 KB optin cap; the B tile is n-major here, see
// below, which is what costs the third stage). A (X rows) XOR-swizzled
// in-row. B is staged TRANSPOSED — B_s[n][k], one W row per smem row,
// stride 40 floats (160 B = 10*16, 16B-aligned): the 16B cp.async vector
// spans 4 consecutive k of ONE W row (the only contiguous direction in the
// V x D W matrix), and the fragment consume B(k=ks+t, n=f*8+g) reads
// banks (8g + ks + t) % 32 — all 32 distinct, conflict-free (the +8 row
// pad is what spreads g; a [k][n] layout would need the vector along n,
// which is a 512 B-strided gather in W — the misaligned-address crash of
// the first cut). Hilbert rasterization over the (N/128 x V/128) grid
// (host-precomputed d2xy order, cached per shape — the gate-up lesson: W is
// 128 MB vs the 24 MB L2, and the curve is worth more on tensor kernels
// than on regblocks). Correction accumulators merge ONCE per k-block (the
// T52 trap). sm_90/sm_100 keep the CUDA-core regblock in
// solution_common.cuh (mma.sync tf32 PTX is ptxas-rejected on sm_90; no
// H100/B200 on this box).
//
// Fragment layouts (verified with delta probes in matrix-multiplication):
// A lane l: a0=(g,t) a1=(g+8,t) a2=(g,t+4) a3=(g+8,t+4); B lane l:
// b0=(t,g) b1=(t+4,g); D lane l: d0=(g,2t) d1=(g,2t+1) d2=(g+8,2t)
// d3=(g+8,2t+1), g = l>>2, t = l&3.
// =====================================================================================
#include <cuda_runtime.h>
#include <math_constants.h>
#include <vector>

#define FLCE_BM 128
#define FLCE_BN 128
#define FLCE_BK 32
#define FLCE_STAGES 2
#define FLCE_BK_STRIDE (FLCE_BK + 8)   // 40 floats per W-row slice (160 B)

__device__ __forceinline__ float flce_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void flce_mma_tf32(float* d, const float* a, const float* b,
                                             const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// One 128x128 z-tile: z[m][n] = sum_k X[row0+m][k] * W[v0+n][k].
// Epilogue folds the tile into per-row chunk partials pm/pL (layout
// [chunk][row]) and captures z[target] into pzt when in this chunk.
__global__ void __launch_bounds__(256)
flce_tensor_kernel(const float* __restrict__ X, const float* __restrict__ W,
                   const int* __restrict__ targets,
                   float* __restrict__ pm, float* __restrict__ pL,
                   float* __restrict__ pzt,
                   int N, int D, int V,
                   const int* __restrict__ tile_order) {
    extern __shared__ float smem[];
    float* A_s = smem;                                        // [2][128][32] XOR-swizzled cols
    float* B_s = smem + FLCE_STAGES * FLCE_BM * FLCE_BK;      // [2][128][40] one W row per row

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    // Hilbert rasterization: concurrent CTAs stay 2D-local, so a wave's W
    // slices stay L2-resident (strip order would stream 48 x 512 KB of W
    // per wave through the 24 MB L2).
    const int linear = tile_order[blockIdx.x + blockIdx.y * gridDim.x];
    const int row0 = (linear / gridDim.x) * FLCE_BM;
    const int v0 = (linear % gridDim.x) * FLCE_BN;
    const int g = lane >> 2, t = lane & 3;

    // 16 accumulator fragments per warp = the warp's 16x128 output band.
    float c[16][4];
    #pragma unroll
    for (int f = 0; f < 16; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) c[f][e] = 0.0f;

    const int nkblk = (D + FLCE_BK - 1) / FLCE_BK;

    // --- staging: 16B cp.async vectors, scalar edge strips in the same launch
    // (T59). A rows are X rows (k = D contiguous); B "columns" are W rows
    // (each W row's 32-k slice is 128 B contiguous — 8 vec4 per row).
    auto stage_ab = [&](int stage, int k0) {
        float* dstA = A_s + stage * FLCE_BM * FLCE_BK;
        float* dstB = B_s + stage * FLCE_BN * FLCE_BK_STRIDE;
        bool a_full = (row0 + FLCE_BM <= N) && ((k0 + FLCE_BK) <= D) && ((D & 3) == 0);
        bool b_full = (v0 + FLCE_BN <= V) && ((k0 + FLCE_BK) <= D) && ((D & 3) == 0);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int idx = tid + j * 256;
            {   // A[m][k]: 4 consecutive k of one X row, XOR-swizzled store
                int m = idx >> 3, k4 = (idx & 7) * 4;
                int gm = row0 + m, gk = k0 + k4;
                unsigned daddr = (unsigned)__cvta_generic_to_shared(
                    dstA + m * FLCE_BK + (k4 ^ ((m & 3) << 3)));
                if (a_full) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(X + (size_t)gm * D + gk));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int k = k4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(
                            dstA + m * FLCE_BK + (k ^ ((m & 3) << 3)));
                        float v = (gm < N && k0 + k < D) ? X[(size_t)gm * D + k0 + k] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            }
            {   // B_s[n][k] = W[v0+n][k0+k]: n-major smem, ONE W row per
                // smem row (stride 40 floats = 160 B — 16B-aligned); the
                // 16B vector spans 4 consecutive k of that W row (the only
                // contiguous direction in the V x D W matrix).
                int n = idx >> 3, k4 = (idx & 7) * 4;
                int gn = v0 + n, gk = k0 + k4;
                unsigned daddr = (unsigned)__cvta_generic_to_shared(
                    dstB + n * FLCE_BK_STRIDE + k4);
                if (b_full) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(W + (size_t)gn * D + gk));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int k = k4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(
                            dstB + n * FLCE_BK_STRIDE + k);
                        float v = (gn < V && k0 + k < D) ? W[(size_t)gn * D + k0 + k] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            }
        }
        // one commit per stage — the wait counts groups (empty paths too)
        asm volatile("cp.async.commit_group;\n");
    };

    #pragma unroll
    for (int s = 0; s < FLCE_STAGES - 1; s++) {
        if (s < nkblk) stage_ab(s, s * FLCE_BK);
        else asm volatile("cp.async.commit_group;\n");
    }

    for (int kb = 0; kb < nkblk; kb++) {
        int stage = kb % FLCE_STAGES;
        const float* sA = A_s + stage * FLCE_BM * FLCE_BK;
        const float* sB = B_s + stage * FLCE_BN * FLCE_BK_STRIDE;
        asm volatile("cp.async.wait_group %0;\n" : : "n"(FLCE_STAGES - 2));
        __syncthreads();

        int next_kb = kb + FLCE_STAGES - 1;
        if (next_kb < nkblk) stage_ab(next_kb % FLCE_STAGES, next_kb * FLCE_BK);

        // A fragments are f-INDEPENDENT: load the 4 k8-chunks once per
        // k-block, reuse across all 16 column fragments.
        const int m0 = warp * 16 + g;
        float A_all[4][4];
        {
            #pragma unroll
            for (int ks = 0; ks < FLCE_BK; ks += 8) {
                int sw0 = (m0 & 3) << 3, sw8 = ((m0 + 8) & 3) << 3;
                A_all[ks >> 3][0] = sA[m0 * FLCE_BK + (ks + t) ^ sw0];
                A_all[ks >> 3][1] = sA[(m0 + 8) * FLCE_BK + (ks + t) ^ sw8];
                A_all[ks >> 3][2] = sA[m0 * FLCE_BK + (ks + t + 4) ^ sw0];
                A_all[ks >> 3][3] = sA[(m0 + 8) * FLCE_BK + (ks + t + 4) ^ sw8];
            }
        }
        #pragma unroll
        for (int f = 0; f < 16; f++) {
            // correction accumulators merge ONCE per k-block (T52 trap)
            float t1[4] = {0,0,0,0}, t2[4] = {0,0,0,0};
            int n0 = f * 8 + g;
            #pragma unroll
            for (int ks = 0; ks < FLCE_BK; ks += 8) {
                float braw[2];
                const float* araw = A_all[ks >> 3];
                // B_s is n-major: B(k, n) lives at [n][k]. Lanes (g,t)
                // read banks (8g + ks + t) % 32 — all 32 distinct
                // (conflict-free; the +8 row pad spreads g).
                braw[0] = sB[n0 * FLCE_BK_STRIDE + (ks + t)];
                braw[1] = sB[n0 * FLCE_BK_STRIDE + (ks + t + 4)];
                float ah[4], al[4], bh[2], bl[2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = flce_to_tf32(araw[e]); al[e] = araw[e] - ah[e]; }
                #pragma unroll
                for (int e = 0; e < 2; e++) { bh[e] = flce_to_tf32(braw[e]); bl[e] = braw[e] - bh[e]; }
                flce_mma_tf32(c[f], ah, bh, c[f]);   // Ah*Bh
                flce_mma_tf32(t1, ah, bl, t1);       // Ah*Bl
                flce_mma_tf32(t2, al, bh, t2);       // Al*Bh
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) c[f][e] += t1[e] + t2[e];
        }
        __syncthreads();
    }
    // drain any still-in-flight cp.async fill before reusing the pipeline
    // smem as the epilogue staging area (the k-loop's last waits only cover
    // consumed stages)
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    // ---- epilogue: stage the D fragments into smem rows, then fold ----
    // D lane (g,t) holds rows {band+g, band+g+8} x cols {f*8+2t, f*8+2t+1};
    // staging through smem makes each row's 128 values addressable by the
    // row's 4-lane quad. Out-of-range v-columns are staged as -inf so exp()
    // gives 0 (the shipped kernel's padding rule).
    // srow REUSES the pipeline smem (the accumulators are done; 128x129
    // floats = 64.5 KB < the 99 KB dynamic allocation).
    __shared__ float* srow_p;
    srow_p = smem;
    // row stride 132 floats (528 B = 33*16): keeps the fold's vec4 reads
    // 16B-aligned (a +1 pad would misalign them — the crash of cut 2)
    const int SROW_STRIDE = FLCE_BN + 4;
    #pragma unroll
    for (int f = 0; f < 16; f++) {
        int gm1 = row0 + warp * 16 + g;
        int gm2 = gm1 + 8;
        int cn1 = f * 8 + 2 * t, cn2 = cn1 + 1;
        if (cn1 < FLCE_BN) {
            if (gm1 < N) srow_p[(gm1 - row0) * SROW_STRIDE + cn1] =
                (v0 + cn1 < V) ? c[f][0] : -CUDART_INF_F;
            if (gm2 < N) srow_p[(gm2 - row0) * SROW_STRIDE + cn1] =
                (v0 + cn1 < V) ? c[f][2] : -CUDART_INF_F;
        }
        if (cn2 < FLCE_BN) {
            if (gm1 < N) srow_p[(gm1 - row0) * SROW_STRIDE + cn2] =
                (v0 + cn2 < V) ? c[f][1] : -CUDART_INF_F;
            if (gm2 < N) srow_p[(gm2 - row0) * SROW_STRIDE + cn2] =
                (v0 + cn2 < V) ? c[f][3] : -CUDART_INF_F;
        }
    }
    __syncthreads();

    // Fold: per row of the warp's band, the 4-lane quad (fixed g, t=0..3)
    // owns all 128 columns — each lane takes a 32-column slab (t*32), folds
    // a local (max, exp-sum), and the quad merges over the t bits ONLY
    // (XOR 1,2 — XOR 4 would cross into the next row's quad; the first
    // cut of this epilogue made both mistakes: 8-column slabs left columns
    // 32-63 unread, and an off<8 merge mixed rows).
    #pragma unroll
    for (int rr = 0; rr < 2; rr++) {
        int r_in_band = rr * 8 + g;          // row's index inside the 16-row band
        int gm = row0 + warp * 16 + r_in_band;
        if (gm >= N) continue;
        float* rowp = srow_p + (warp * 16 + r_in_band) * SROW_STRIDE;
        const int cbase = t * 32;
        // local fold over this lane's 32-column slab
        float m_c = -CUDART_INF_F;
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            // 8 columns per vec4 read
            const float* p4 = rowp + cbase + q * 8;
            unsigned a0 = (unsigned)__cvta_generic_to_shared(p4);
            unsigned a1 = (unsigned)__cvta_generic_to_shared(p4 + 4);
            float v0_, v1_, v2_, v3_, v4_, v5_, v6_, v7_;
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                         : "=f"(v0_), "=f"(v1_), "=f"(v2_), "=f"(v3_) : "r"(a0));
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                         : "=f"(v4_), "=f"(v5_), "=f"(v6_), "=f"(v7_) : "r"(a1));
            m_c = fmaxf(m_c, fmaxf(fmaxf(v0_, v1_), fmaxf(v2_, v3_)));
            m_c = fmaxf(m_c, fmaxf(fmaxf(v4_, v5_), fmaxf(v6_, v7_)));
        }
        // quad merge over the t bits (stays inside this row's 4 lanes)
        m_c = fmaxf(m_c, __shfl_xor_sync(0xffffffffu, m_c, 1));
        m_c = fmaxf(m_c, __shfl_xor_sync(0xffffffffu, m_c, 2));
        // exp-sum of the slab relative to the row's chunk max
        float L_c = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            const float* p4 = rowp + cbase + q * 8;
            unsigned a0 = (unsigned)__cvta_generic_to_shared(p4);
            unsigned a1 = (unsigned)__cvta_generic_to_shared(p4 + 4);
            float v0_, v1_, v2_, v3_, v4_, v5_, v6_, v7_;
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                         : "=f"(v0_), "=f"(v1_), "=f"(v2_), "=f"(v3_) : "r"(a0));
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                         : "=f"(v4_), "=f"(v5_), "=f"(v6_), "=f"(v7_) : "r"(a1));
            L_c += __expf(v0_ - m_c) + __expf(v1_ - m_c) + __expf(v2_ - m_c) + __expf(v3_ - m_c);
            L_c += __expf(v4_ - m_c) + __expf(v5_ - m_c) + __expf(v6_ - m_c) + __expf(v7_ - m_c);
        }
        L_c += __shfl_xor_sync(0xffffffffu, L_c, 1);
        L_c += __shfl_xor_sync(0xffffffffu, L_c, 2);
        // target capture: exactly one (chunk, lane) slab contains targets[gm]
        int tgt = targets[gm];
        // pm/pL are indexed by the CHUNK this block owns — under the Hilbert
        // order that is (linear % gridDim.x), NOT blockIdx.y.
        int chunk = linear % gridDim.x;
        if (t == 0) {
            pm[(size_t)chunk * N + gm] = m_c;
            pL[(size_t)chunk * N + gm] = L_c;
        }
        if (tgt >= v0 + cbase && tgt < v0 + cbase + 32 && tgt < V) {
            pzt[gm] = rowp[tgt - v0];
        }
    }
}

// ---------------- merge kernel: online LSE over the chunk partials ----
// One thread per row: m* = max_c m_c; lse = m* + log(sum_c L_c e^{m_c-m*});
// partials[row] = lse - z_target. All -inf chunks contribute 0.
__global__ void flce_merge_kernel(const float* __restrict__ pm, const float* __restrict__ pL,
                                 const float* __restrict__ pzt,
                                 float* __restrict__ partials, int N, int VC) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    float m_star = -CUDART_INF_F;
    for (int c = 0; c < VC; c++) m_star = fmaxf(m_star, pm[(size_t)c * N + row]);
    float L = 0.0f;
    for (int c = 0; c < VC; c++) {
        float mc = pm[(size_t)c * N + row];
        if (mc == -CUDART_INF_F) continue;
        L += pL[(size_t)c * N + row] * __expf(mc - m_star);
    }
    float lse = (L > 0.0f) ? m_star + __logf(L) : m_star;
    partials[row] = lse - pzt[row];
}

// block reduce of the per-row partials (double) — the shipped baseline's
// kernel, verbatim.
__global__ void flce_reduce_kernel(const float* __restrict__ partials, float* __restrict__ loss,
                                   int N) {
    __shared__ double s_red[32];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    double p = 0.0;
    for (int i = blockIdx.x * blockDim.x + tid; i < N; i += gridDim.x * blockDim.x)
        p += (double)partials[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, (double)p, off);
    if (lane == 0) s_red[warp] = p;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        atomicAdd(loss, (float)(t / (double)N));   // loss pre-zeroed by caller
    }
}

// Hilbert d2xy (Warren, Hacker's Delight ch. 7-2) — same host code as the
// gate-up/matrix-multiplication kernels.
static void flce_hilbert_d2xy(int s, unsigned d, int* xp, int* yp) {
    int rx, ry, t = d;
    *xp = *yp = 0;
    for (int i = 0; i < s; i++) {
        rx = 1 & (t / 2);
        ry = 1 & (t ^ rx);
        if (ry == 0) {
            if (rx == 1) { *xp = (1 << i) - 1 - *xp; *yp = (1 << i) - 1 - *yp; }
            int tmp = *xp; *xp = *yp; *yp = tmp;
        }
        *xp += (1 << i) * rx;
        *yp += (1 << i) * ry;
        t /= 4;
    }
}

static int flce_gx = 0, flce_gy = 0;
static int* flce_order = nullptr;
static size_t flce_order_cap = 0;

static void flce_ensure_hilbert_order(int gx, int gy) {
    if (gx == flce_gx && gy == flce_gy && flce_order) return;
    int side = 1, s = 0;
    while (side < gx || side < gy) { side <<= 1; s++; }
    size_t need = (size_t)gx * gy;
    if (need > flce_order_cap) {
        if (flce_order) cudaFree(flce_order);
        flce_order_cap = need + need / 2;
        cudaMalloc(&flce_order, flce_order_cap * 4);
    }
    std::vector<int> h_order;
    h_order.reserve(need);
    for (unsigned d = 0; d < (unsigned)side * side && (int)h_order.size() < (int)need; d++) {
        int x, y;
        flce_hilbert_d2xy(s, d, &x, &y);
        if (x < gx && y < gy) h_order.push_back(y * gx + x);   // y = row (N), x = col (V)
    }
    cudaMemcpy(flce_order, h_order.data(), need * 4, cudaMemcpyHostToDevice);
    flce_gx = gx; flce_gy = gy;
}

static bool flce_smem_configured = false;

// X, W, targets, loss are device pointers
extern "C" void solve(const float* X, const float* W, const int* targets, float* loss, int N, int D,
                      int V) {
    if (N <= 0 || V <= 0) return;
    const int VC = (V + FLCE_BN - 1) / FLCE_BN;
    // workspaces cached across calls (the 2d-fft lesson)
    static float *pm = nullptr, *pL = nullptr, *pzt = nullptr, *partials = nullptr;
    static int cap_n = 0, cap_vc = 0;
    if (cap_n < N || cap_vc < VC) {
        if (pm) { cudaFree(pm); cudaFree(pL); cudaFree(pzt); cudaFree(partials); }
        cudaMalloc(&pm, (size_t)N * VC * 4);
        cudaMalloc(&pL, (size_t)N * VC * 4);
        cudaMalloc(&pzt, (size_t)N * 4);
        cudaMalloc(&partials, (size_t)N * 4);
        cap_n = N; cap_vc = VC;
    }
    cudaMemsetAsync(pzt, 0, (size_t)N * 4);
    cudaMemsetAsync(loss, 0, 4);
    size_t smem_bytes = (size_t)FLCE_STAGES *
                        (FLCE_BM * FLCE_BK + FLCE_BN * FLCE_BK_STRIDE) * sizeof(float);
    if (!flce_smem_configured) {
        cudaFuncSetAttribute(flce_tensor_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        flce_smem_configured = true;
    }
    dim3 grid((V + FLCE_BN - 1) / FLCE_BN, (N + FLCE_BM - 1) / FLCE_BM);
    flce_ensure_hilbert_order(grid.x, grid.y);
    flce_tensor_kernel<<<grid, 256, smem_bytes>>>(X, W, targets, pm, pL, pzt, N, D, V,
                                                 flce_order);
    flce_merge_kernel<<<(N + 255) / 256, 256>>>(pm, pL, pzt, partials, N, VC);
    flce_reduce_kernel<<<(N + 255) / 256, 256>>>(partials, loss, N);
    cudaDeviceSynchronize();
}
