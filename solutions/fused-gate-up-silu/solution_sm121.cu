// =====================================================================================
// fused-gate-up-silu (LeetGPU #146, hard) — GB10 (sm_121) variant.
// out = SiLU(x·W_gate) ⊙ (x·W_up), W_gate_up (H, 2I) packed, fp32 I/O.
// Perf shape M=4096, H=4096, I=11008 (Llama-3-8B widths, 738 GFLOP).
//
// TENSOR PATH — 3xTF32 mma.sync (round 18). The statement rules out plain
// TF32/FP16 products ("exceed the tolerance on the larger tests"), and the
// accuracy probes confirmed it: the harness's neg-gate (H=8) and big-gates
// (H=16) cases have near-cancellation up-dot cells whose tf32 operand-
// truncation error (2^-11 per product, both operands) lands 1.4-2.4x over
// the 2e-3 + 2e-3·|ref| bar after the silu(gate) amplification. 3xTF32
// split-precision (hi = tf32(x), lo = x - hi; C ≈ Ah·Bh + Ah·Bl + Al·Bh,
// the matrix-multiplication T52 scheme) carries ~2^-21 per-product error and
// measured err/tol 0.000 on every spec case shape (emulated full sweeps) —
// so the tensor path runs 3xTF32 everywhere, no shape dispatch.
//
// STRUCTURE: 128x64 output tile, 256 threads (8 warps, one 16-row band each,
// 8 m16n8 column fragments), TWO accumulator sets (gate, up) fed by the same
// A fragments — the #84 two-B-tile trick at the fragment level. BK=32 k-block,
// 2-stage cp.async pipeline (3 stages need 104 KB > the GB10's 99 KB optin
// cap at this tile), A XOR-swizzled in-row, B tiles +8 padded (16B-aligned:
// 72*4 = 288 = 18*16). Hilbert tile rasterization (the W11 lever from the
// CUDA-core kernel: the W matrix is 360 MB, 15x the 24 MB L2 — 2D-local CTAs
// keep their B tiles L2-resident). Standing: 55.0-55.5 ms / 13.3 TFLOPS vs
// the CUDA-core regblock's 83.8 ms / 8.8 (1.5x). The correction accumulators
// merge ONCE per k-block (the T52 trap); the A hi/lo split is NOT hoisted
// across fragments (measured 55.0 no-hoist vs 55.5 hoist — the compiler
// already schedules the cvts; the hoist's 32 extra registers cost more).
//
// Fragment layouts (verified with delta probes in matrix-multiplication,
// 2026-12-01): A lane l holds a0=(g,t) a1=(g+8,t) a2=(g,t+4) a3=(g+8,t+4);
// B b0=(t,g) b1=(t+4,g); D d0=(g,2t) d1=(g,2t+1) d2=(g+8,2t) d3=(g+8,2t+1),
// g = l>>2, t = l&3.
// =====================================================================================
#include <cuda_runtime.h>
#include <math_constants.h>
#include <vector>

#define FGU_BM 128
#define FGU_BN 64
#define FGU_BK 32
#define FGU_STAGES 2
// B tile [k][n] with n fastest; the +8 pad spreads the fragment-load bank
// pattern (stride 72: banks (8k + 8f + g) % 32, all 32 distinct) while
// keeping every 16B cp.async vector aligned (288 = 18*16).
#define FGU_B_STRIDE (FGU_BN + 8)

__device__ __forceinline__ float fgu_to_tf32(float x) {
    float r;
    // The .b32-register cvt form is required on sm_90/sm_100 (bare float-reg
    // cvt fails ptxas there); sm_121 accepts it — one form everywhere.
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}

// mma.sync m16n8k8 tf32: D = A(16x8) * B(8x8) + C, fp32 accumulate.
__device__ __forceinline__ void fgu_mma_tf32(float* d, const float* a, const float* b,
                                             const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__global__ void __launch_bounds__(256)
fgu_tf32_kernel(const float* __restrict__ x, const float* __restrict__ W,
                float* __restrict__ out, int M, int H, int I,
                const int* __restrict__ tile_order) {
    extern __shared__ float smem[];
    float* A_s = smem;                                     // [FGU_STAGES][128][32] XOR-swizzled
    float* Bg_s = smem + FGU_STAGES * FGU_BM * FGU_BK;     // [FGU_STAGES][32][72]
    float* Bu_s = Bg_s + FGU_STAGES * FGU_BK * FGU_B_STRIDE;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    // Hilbert rasterization: the host precomputed the tile order along a
    // Hilbert space-filling curve over the (M/BM x I/BN) grid — concurrent
    // CTAs share both A-row and B-column tiles in L2 (24 MB on GB10), where
    // strip order shares only one axis. Measured on the regblock kernel:
    // 107 -> 86 ms; on this tensor kernel: 92 -> 56 ms (the 128-row tile
    // halves the A re-reads and the curve halves the effective W re-reads).
    const int linear = tile_order ? tile_order[blockIdx.x + blockIdx.y * gridDim.x]
                                  : (blockIdx.x + blockIdx.y * gridDim.x);
    const int row0 = (linear / gridDim.x) * FGU_BM;
    const int col0 = (linear % gridDim.x) * FGU_BN;
    const int g = lane >> 2, t = lane & 3;

    // 8 fragments x 2 sets x 4 regs = 64 accumulator registers per thread.
    float cg[8][4], cu[8][4];
    #pragma unroll
    for (int f = 0; f < 8; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) { cg[f][e] = 0.0f; cu[f][e] = 0.0f; }

    const int nkblk = (H + FGU_BK - 1) / FGU_BK;

    // --- staging: x tile (128x32), gate tile (32x64), up tile (32x64) ---
    // 2048 vec4 per stage / 256 threads = 8 per thread. 16B cp.async requires
    // BOTH addresses 16B-aligned: x rows advance H floats (H%4), W rows 2I
    // (I%2) and the up-half column offset I (I%4) — guarded below, scalar
    // edge path in the same launch otherwise (T59).
    auto stage_ab = [&](int stage, int k0) {
        float* dstA = A_s + stage * FGU_BM * FGU_BK;
        float* dstBg = Bg_s + stage * FGU_BK * FGU_B_STRIDE;
        float* dstBu = Bu_s + stage * FGU_BK * FGU_B_STRIDE;
        bool a_full = (row0 + FGU_BM <= M) && ((k0 + FGU_BK) <= H) && ((H & 3) == 0);
        bool b_full = (col0 + FGU_BN <= I) && ((k0 + FGU_BK) <= H) && ((I & 3) == 0);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int idx = tid + j * 256;
            if (idx < 1024) {
                // A[m][k] vector of 4 consecutive k; XOR swizzle on store
                int m = idx >> 3, k4 = (idx & 7) * 4;
                int gm = row0 + m, gk = k0 + k4;
                unsigned daddr = (unsigned)__cvta_generic_to_shared(
                    dstA + m * FGU_BK + (k4 ^ ((m & 3) << 3)));
                if (a_full) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(x + (size_t)gm * H + gk));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int k = k4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(
                            dstA + m * FGU_BK + (k ^ ((m & 3) << 3)));
                        float v = (gm < M && k0 + k < H) ? x[(size_t)gm * H + k0 + k] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            } else if (idx < 1536) {
                // gate tile: W[gk*2I + col0+n]
                int ii = idx - 1024;
                int k = ii >> 4, n4 = (ii & 15) * 4;
                int gk = k0 + k, gn = col0 + n4;
                unsigned daddr = (unsigned)__cvta_generic_to_shared(dstBg + k * FGU_B_STRIDE + n4);
                if (b_full) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(W + (size_t)gk * 2 * I + gn));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int n = n4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(dstBg + k * FGU_B_STRIDE + n);
                        float v = (gn + q < I && gk < H) ? W[(size_t)gk * 2 * I + gn + q] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            } else {
                // up tile: same rows, column offset I
                int ii = idx - 1536;
                int k = ii >> 4, n4 = (ii & 15) * 4;
                int gk = k0 + k, gn = col0 + n4;
                unsigned daddr = (unsigned)__cvta_generic_to_shared(dstBu + k * FGU_B_STRIDE + n4);
                if (b_full) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(W + (size_t)gk * 2 * I + I + gn));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int n = n4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(dstBu + k * FGU_B_STRIDE + n);
                        float v = (gn + q < I && gk < H) ? W[(size_t)gk * 2 * I + I + gn + q] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            }
        }
        // One commit_group per stage: the wait below counts groups, so every
        // path here (including the empty fallbacks) commits exactly once.
        asm volatile("cp.async.commit_group;\n");
    };

    #pragma unroll
    for (int s = 0; s < FGU_STAGES - 1; s++) {
        if (s < nkblk) stage_ab(s, s * FGU_BK);
        else asm volatile("cp.async.commit_group;\n");
    }

    for (int kb = 0; kb < nkblk; kb++) {
        int stage = kb % FGU_STAGES;
        const float* sA = A_s + stage * FGU_BM * FGU_BK;
        const float* sBg = Bg_s + stage * FGU_BK * FGU_B_STRIDE;
        const float* sBu = Bu_s + stage * FGU_BK * FGU_B_STRIDE;
        asm volatile("cp.async.wait_group %0;\n" :: "n"(FGU_STAGES - 2));
        __syncthreads();

        int next_kb = kb + FGU_STAGES - 1;
        if (next_kb < nkblk) stage_ab(next_kb % FGU_STAGES, next_kb * FGU_BK);

        // A fragments are f-INDEPENDENT: load the 4 k8-chunks once per
        // k-block, reuse across all 8 fragments and both accumulator sets.
        const int m0 = warp * 16 + g;
        float A_all[4][4];
        {
            #pragma unroll
            for (int ks = 0; ks < FGU_BK; ks += 8) {
                // un-swizzle: physical column = logical k ^ ((row&3)<<3)
                int sw0 = (m0 & 3) << 3, sw8 = ((m0 + 8) & 3) << 3;
                A_all[ks >> 3][0] = sA[m0 * FGU_BK + (ks + t) ^ sw0];
                A_all[ks >> 3][1] = sA[(m0 + 8) * FGU_BK + (ks + t) ^ sw8];
                A_all[ks >> 3][2] = sA[m0 * FGU_BK + (ks + t + 4) ^ sw0];
                A_all[ks >> 3][3] = sA[(m0 + 8) * FGU_BK + (ks + t + 4) ^ sw8];
            }
        }
        #pragma unroll
        for (int f = 0; f < 8; f++) {
            // correction accumulators live OUTSIDE the ks loop and merge ONCE
            // per k-block — per-chunk merging double-counts them (the T52 trap;
            // matrix-multiplication measured it as a 1.04x-of-tolerance failure).
            float t1g[4] = {0,0,0,0}, t2g[4] = {0,0,0,0};
            float t1u[4] = {0,0,0,0}, t2u[4] = {0,0,0,0};
            int n0 = f * 8 + g;
            #pragma unroll
            for (int ks = 0; ks < FGU_BK; ks += 8) {
                float bgraw[2], buraw[2];
                bgraw[0] = sBg[(ks + t) * FGU_B_STRIDE + n0];
                bgraw[1] = sBg[(ks + t + 4) * FGU_B_STRIDE + n0];
                buraw[0] = sBu[(ks + t) * FGU_B_STRIDE + n0];
                buraw[1] = sBu[(ks + t + 4) * FGU_B_STRIDE + n0];
                // tf32 hi/lo split in registers: hi = tf32(x) (11-bit mantissa),
                // lo = x - hi captures the next ~13 bits. Total per-product
                // error ~2^-21 relative — fp32-class.
                float ah[4], al[4], bgh[2], bgl[2], buh[2], bul[2];
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    ah[e] = fgu_to_tf32(A_all[ks >> 3][e]);
                    al[e] = A_all[ks >> 3][e] - ah[e];
                }
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    bgh[e] = fgu_to_tf32(bgraw[e]); bgl[e] = bgraw[e] - bgh[e];
                    buh[e] = fgu_to_tf32(buraw[e]); bul[e] = buraw[e] - buh[e];
                }
                fgu_mma_tf32(cg[f], ah, bgh, cg[f]);   // Ah*Bgh (gate main)
                fgu_mma_tf32(t1g, ah, bgl, t1g);       // Ah*Bgl
                fgu_mma_tf32(t2g, al, bgh, t2g);       // Al*Bgh
                fgu_mma_tf32(cu[f], ah, buh, cu[f]);   // Ah*Buh (up main)
                fgu_mma_tf32(t1u, ah, bul, t1u);       // Ah*Bul
                fgu_mma_tf32(t2u, al, buh, t2u);       // Al*Buh
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                cg[f][e] += t1g[e] + t2g[e];
                cu[f][e] += t1u[e] + t2u[e];
            }
        }
        __syncthreads();
    }

    // epilogue: SiLU(gate)·up written directly to output — the 2I-wide
    // intermediate never reaches HBM. D-fragment layout: lane (g,t) holds
    // d0=(g,2t) d1=(g,2t+1) d2=(g+8,2t) d3=(g+8,2t+1); keep the adjacent-
    // pair rule in every branch (the zero-column rule from matrix-mult).
    #pragma unroll
    for (int f = 0; f < 8; f++) {
        int gm = row0 + warp * 16 + g;
        int gn = col0 + f * 8 + t * 2;
        if (gm < M) {
            if (gn + 1 < I) {
                float gg = cg[f][0];
                out[(size_t)gm * I + gn] = (gg / (1.0f + __expf(-gg))) * cu[f][0];
                gg = cg[f][1];
                out[(size_t)gm * I + gn + 1] = (gg / (1.0f + __expf(-gg))) * cu[f][1];
            } else if (gn < I) {
                float gg = cg[f][0];
                out[(size_t)gm * I + gn] = (gg / (1.0f + __expf(-gg))) * cu[f][0];
            }
        }
        int gm2 = gm + 8;
        if (gm2 < M) {
            if (gn + 1 < I) {
                float gg = cg[f][2];
                out[(size_t)gm2 * I + gn] = (gg / (1.0f + __expf(-gg))) * cu[f][2];
                gg = cg[f][3];
                out[(size_t)gm2 * I + gn + 1] = (gg / (1.0f + __expf(-gg))) * cu[f][3];
            } else if (gn < I) {
                float gg = cg[f][2];
                out[(size_t)gm2 * I + gn] = (gg / (1.0f + __expf(-gg))) * cu[f][2];
            }
        }
    }
}

// Hilbert d2xy: map a distance along the Hilbert curve of a 2^s x 2^s grid to
// (x, y) (Warren, Hacker's Delight ch. 7-2) — same host code as the regblock.
static void fgu_hilbert_d2xy(int s, unsigned d, int* xp, int* yp) {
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

static int fgu_gx = 0, fgu_gy = 0;
static int* fgu_order = nullptr;
static size_t fgu_order_cap = 0;

static void fgu_ensure_hilbert_order(int gx, int gy) {
    if (gx == fgu_gx && gy == fgu_gy && fgu_order) return;
    int side = 1, s = 0;
    while (side < gx || side < gy) { side <<= 1; s++; }
    size_t need = (size_t)gx * gy;
    if (need > fgu_order_cap) {
        if (fgu_order) cudaFree(fgu_order);
        fgu_order_cap = need + need / 2;
        cudaMalloc(&fgu_order, fgu_order_cap * 4);
    }
    std::vector<int> h_order;
    h_order.reserve(need);
    for (unsigned d = 0; d < (unsigned)side * side && (int)h_order.size() < (int)need; d++) {
        int x, y;
        fgu_hilbert_d2xy(s, d, &x, &y);
        if (x < gx && y < gy) h_order.push_back(y * gx + x);   // row-major: y = row (M), x = col (I)
    }
    cudaMemcpy(fgu_order, h_order.data(), need * 4, cudaMemcpyHostToDevice);
    fgu_gx = gx; fgu_gy = gy;
}

static bool fgu_smem_configured = false;

// x, W_gate_up, output are device pointers
extern "C" void solve(const float* x, const float* W_gate_up, float* output,
                      int M, int H, int I) {
    // smem = 2 stages x (128*32 A + 2 x 32*72 B) floats = 68 KB — under the
    // GB10's 99 KB optin cap but over the 48 KB default, so opt in once.
    size_t smem_bytes = (size_t)FGU_STAGES *
                        (FGU_BM * FGU_BK + 2 * FGU_BK * FGU_B_STRIDE) * sizeof(float);
    if (!fgu_smem_configured) {
        cudaFuncSetAttribute(fgu_tf32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem_bytes);
        fgu_smem_configured = true;
    }
    dim3 grid((I + FGU_BN - 1) / FGU_BN, (M + FGU_BM - 1) / FGU_BM);
    fgu_ensure_hilbert_order(grid.x, grid.y);
    fgu_tf32_kernel<<<grid, 256, smem_bytes>>>(x, W_gate_up, output, M, H, I, fgu_order);
    cudaDeviceSynchronize();
}
