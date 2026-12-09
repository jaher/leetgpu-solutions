// =====================================================================================
// multi-lora-batched-linear (LeetGPU #133, medium) — GB10 (sm_121) variant.
//
// ROUND-21 TENSOR PATH — 3xTF32 mma.sync m16n8k8 for the base GEMM
// (y = x·W), the dense part that dominates runtime (34.4 GFLOP at the perf
// shape vs the LoRA path's 0.4 GFLOP). The shipped CUDA-core regblock ran
// the perf shape at 8.01 TFLOPS; the dense tensor machinery
// (matrix-multiplication / muon-optimizer / fused-layernorm-linear-gelu)
// reaches 11-13 TF on this box. The LoRA low-rank passes are rank-16
// gather-GEMVs — mma-inexpressible at this rank — and keep their exact
// CUDA-core kernels.
//
// TOLERANCE GATE (probed FIRST, /tmp/mlora21/probe_tol.cpp, harness
// distribution uniform [-1,1], double reference, bar 2e-3 + 2e-3·|ref|,
// K=N=4096, 600 sampled cells x 5 seeds):
//   plain tf32: 23-39/600 cells BAD (4-6.5%), worst err/bar 0.02-0.82 —
//     the 11-bit mantissa truncation, same class as grouped-gemm K=4096.
//   3xTF32 (hi = tf32(x), lo = x - hi; C = Ah*Bh + Ah*Bl + Al*Bh,
//     corrections merged once per k-block): 0 bad cells at every seed,
//     worst err/bar 0.0001-0.0002 — 5000x under the bar, the same class
//     as the fp32-seq accumulation noise itself (which measures
//     0.0003-0.0017). The dropped Al*Bl term is a fixed 2^-22-relative
//     floor that CANNOT sum constructively over K (lo magnitudes are
//     ~2^-11 of the operands).
//   fp32-seq control: 0 bad, worst 0.0003-0.0017 (the reference's own
//     noise class — the probe's validation that the bar is calibrated to
//     fp32-accumulation reassociation, not exactness).
//
// STRUCTURE (the muon-optimizer gpt2 pattern verbatim): 128x128 output
// tile, 256 threads (8 warps, one 16-row band each, 16 m16n8 column
// fragments per warp), BK=32 k-block, 2-stage cp.async pipeline (66 KB —
// 3 stages would need 99 KB = the GB10 optin cap), A XOR-swizzled in-row,
// B tile +8-padded (stride 136: fragment-load banks all 32 distinct,
// 544 = 34*16 keeps every cp.async vector aligned), Hilbert tile
// rasterization (host d2xy order cached per shape — W is 64 MB vs the
// 24 MB L2; strip order re-reads the N axis 32x). Zero-padded scalar
// edge strips in the same launch (T59): partial tiles are exact, so the
// gate is a pure size threshold.
//
// WORKSPACE: the z buffer (T*R floats) is cached grow-on-demand (the
// round-09 NEGLIGIBLE verdict was measured at the 4.289 ms wall —
// 1 malloc ~0.9%; at a ~2 ms wall it is a 2x larger fraction, the
// linear-attention/MLA lesson).
//
// DISPATCH: tensor base GEMM when T >= 128 && N >= 128 && K >= 32 (the
// perf shape and every large shape; partial tiles exact via zero-padded
// edge staging — size gate, not alignment: the kernel's own scalar edge
// path handles any K/N, but the CUDA-core regblock is faster for small
// shapes and stays exact). Everything else — the whole harness edge suite
// (3x2x2, 4x8x6, 8x32x16, 7x17x13) — takes the exact fp32 CUDA-core
// path in solution_common.cuh (multi_lora_cuda_core_solve).
// sm_90/sm_100 keep the CUDA-core path entirely (mma.sync tf32 PTX is
// ptxas-rejected on sm_90; no H100/B200 on this box).
// =====================================================================================
#include "solution_common.cuh"

#include <vector>

#define ML21_BM 128
#define ML21_BN 128
#define ML21_BK 32
#define ML21_STAGES 2
// B tile [k][n], n fastest; the +8 pad spreads the fragment-load bank
// pattern (stride 136: banks (8k + 8f + g) % 32, all 32 distinct) while
// keeping every 16B cp.async vector aligned (544 = 34*16).
#define ML21_B_STRIDE (ML21_BN + 8)

__device__ __forceinline__ float ml21_to_tf32(float x) {
    float r;
    // The .b32-register cvt form is required on sm_90/sm_100 (bare
    // float-reg cvt fails ptxas there); sm_121 accepts both — one form.
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;}"
        : "=f"(r) : "f"(x));
    return r;
}
// mma.sync m16n8k8 tf32: D = A(16x8) * B(8x8) + C, fp32 accumulate.
// Fragment layouts (delta-probed in matrix-multiplication, 2026-12-01):
// A lane l: a0=(g,t) a1=(g+8,t) a2=(g,t+4) a3=(g+8,t+4); B lane l:
// b0=(t,g) b1=(t+4,g); D lane l: d0=(g,2t) d1=(g,2t+1) d2=(g+8,2t)
// d3=(g+8,2t+1), g = l>>2, t = l&3.
__device__ __forceinline__ void ml21_mma_tf32(float* d, const float* a, const float* b,
                                              const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// y = x·W over a 128x128 output tile; zero-padded edge staging keeps
// partial tiles exact (out-of-range rows/cols stage as 0 and compute
// garbage-free zeros the epilogue never stores).
__global__ void __launch_bounds__(256)
ml21_tensor_kernel(const float* __restrict__ A, const float* __restrict__ B,
                   float* __restrict__ C, int M, int N, int K,
                   const int* __restrict__ tile_order) {
    extern __shared__ float smem[];
    float* A_s = smem;                                   // [ML21_STAGES][128][32] XOR-swizzled cols
    float* B_s = smem + ML21_STAGES * ML21_BM * ML21_BK; // [ML21_STAGES][32][136]

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    // Hilbert rasterization: concurrent CTAs stay 2D-local, so a wave's
    // operand slices stay L2-resident (strip order re-reads one axis).
    const int linear = tile_order[blockIdx.x + blockIdx.y * gridDim.x];
    const int row0 = (linear / gridDim.x) * ML21_BM;
    const int col0 = (linear % gridDim.x) * ML21_BN;
    const int g = lane >> 2, t = lane & 3;

    // 16 accumulator fragments per warp = 16 columns x 16 rows = the warp's
    // 16x128 output band. 64 registers of accumulator state.
    float c[16][4];
    #pragma unroll
    for (int f = 0; f < 16; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) c[f][e] = 0.0f;

    const int nkblk = (K + ML21_BK - 1) / ML21_BK;

    auto stage_ab = [&](int stage, int k0) {
        float* dstA = A_s + stage * ML21_BM * ML21_BK;
        float* dstB = B_s + stage * ML21_BK * ML21_B_STRIDE;
        bool a_full = (row0 + ML21_BM <= M) && ((k0 + ML21_BK) <= K) && ((K & 3) == 0);
        bool b_full = (col0 + ML21_BN <= N) && ((k0 + ML21_BK) <= K) && ((N & 3) == 0);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int idx = tid + j * 256;
            {   // A[m][k] vector of 4 consecutive k
                int m = idx >> 3, k4 = (idx & 7) * 4;
                int gm = row0 + m, gk = k0 + k4;
                unsigned daddr = (unsigned)__cvta_generic_to_shared(
                    dstA + m * ML21_BK + (k4 ^ ((m & 3) << 3)));
                if (a_full) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(A + (size_t)gm * K + gk));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int k = k4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(
                            dstA + m * ML21_BK + (k ^ ((m & 3) << 3)));
                        float v = (gm < M && k0 + k < K) ? A[(size_t)gm * K + k0 + k] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            }
            {   // B[k][n] vector of 4 consecutive n
                int k = idx >> 5, n4 = (idx & 31) * 4;
                int gk = k0 + k, gn = col0 + n4;
                unsigned daddr = (unsigned)__cvta_generic_to_shared(
                    dstB + k * ML21_B_STRIDE + n4);
                if (b_full) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(B + (size_t)gk * N + gn));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int n = n4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(
                            dstB + k * ML21_B_STRIDE + n);
                        float v = (gn + q < N && gk < K) ? B[(size_t)gk * N + gn + q] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            }
        }
        // one commit per stage — the wait counts groups (empty paths too)
        asm volatile("cp.async.commit_group;\n");
    };

    #pragma unroll
    for (int s = 0; s < ML21_STAGES - 1; s++) {
        if (s < nkblk) stage_ab(s, s * ML21_BK);
        else asm volatile("cp.async.commit_group;\n");
    }

    for (int kb = 0; kb < nkblk; kb++) {
        int stage = kb % ML21_STAGES;
        const float* sA = A_s + stage * ML21_BM * ML21_BK;
        const float* sB = B_s + stage * ML21_BK * ML21_B_STRIDE;
        asm volatile("cp.async.wait_group %0;\n" :: "n"(ML21_STAGES - 2));
        __syncthreads();

        int next_kb = kb + ML21_STAGES - 1;
        if (next_kb < nkblk) stage_ab(next_kb % ML21_STAGES, next_kb * ML21_BK);

        // A fragments are f-INDEPENDENT: load the 4 k8-chunks once per
        // k-block, reuse across all 16 column fragments.
        const int m0 = warp * 16 + g;
        float A_all[4][4];
        {
            #pragma unroll
            for (int ks = 0; ks < ML21_BK; ks += 8) {
                // un-swizzle: physical column = logical k ^ ((row&3)<<3)
                int sw0 = (m0 & 3) << 3, sw8 = ((m0 + 8) & 3) << 3;
                A_all[ks >> 3][0] = sA[m0 * ML21_BK + (ks + t) ^ sw0];
                A_all[ks >> 3][1] = sA[(m0 + 8) * ML21_BK + (ks + t) ^ sw8];
                A_all[ks >> 3][2] = sA[m0 * ML21_BK + (ks + t + 4) ^ sw0];
                A_all[ks >> 3][3] = sA[(m0 + 8) * ML21_BK + (ks + t + 4) ^ sw8];
            }
        }
        #pragma unroll
        for (int f = 0; f < 16; f++) {
            // correction accumulators merge ONCE per k-block (the T52 trap)
            float t1[4] = {0,0,0,0}, t2[4] = {0,0,0,0};
            int n0 = f * 8 + g;
            #pragma unroll
            for (int ks = 0; ks < ML21_BK; ks += 8) {
                float braw[2];
                const float* araw = A_all[ks >> 3];
                braw[0] = sB[(ks + t) * ML21_B_STRIDE + n0];
                braw[1] = sB[(ks + t + 4) * ML21_B_STRIDE + n0];
                // tf32 hi/lo split in registers: hi = tf32(x) (11-bit
                // mantissa), lo = x - hi captures the next ~13 bits.
                float ah[4], al[4], bh[2], bl[2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = ml21_to_tf32(araw[e]); al[e] = araw[e] - ah[e]; }
                #pragma unroll
                for (int e = 0; e < 2; e++) { bh[e] = ml21_to_tf32(braw[e]); bl[e] = braw[e] - bh[e]; }
                ml21_mma_tf32(c[f], ah, bh, c[f]);   // Ah*Bh  (main product)
                ml21_mma_tf32(t1, ah, bl, t1);       // Ah*Bl  (correction 1)
                ml21_mma_tf32(t2, al, bh, t2);       // Al*Bh  (correction 2)
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) c[f][e] += t1[e] + t2[e];
        }
        __syncthreads();
    }

    // epilogue: direct stores, adjacent-pair rule in every branch (the
    // zero-column rule: EVERY branch stores both members of a d-pair).
    #pragma unroll
    for (int f = 0; f < 16; f++) {
        int gm = row0 + warp * 16 + g;
        int gn = col0 + f * 8 + t * 2;
        if (gm < M && gn + 1 < N) {
            asm volatile("st.global.v2.f32 [%0], {%1,%2};\n"
                         :: "l"(C + (size_t)gm * N + gn), "f"(c[f][0]), "f"(c[f][1]));
        } else if (gm < M && gn < N) {
            C[(size_t)gm * N + gn] = c[f][0];
        }
        int gm2 = gm + 8;
        if (gm2 < M && gn + 1 < N) {
            asm volatile("st.global.v2.f32 [%0], {%1,%2};\n"
                         :: "l"(C + (size_t)gm2 * N + gn), "f"(c[f][2]), "f"(c[f][3]));
        } else if (gm2 < M && gn < N) {
            C[(size_t)gm2 * N + gn] = c[f][2];
        }
    }
}

// ---- Hilbert d2xy (host, same as muon-optimizer) -----------------------
static void ml21_hilbert_d2xy(int s, unsigned d, int* xp, int* yp) {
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
static int ml21_gx = 0, ml21_gy = 0;
static int* ml21_order = nullptr;
static size_t ml21_order_cap = 0;
static void ml21_ensure_hilbert_order(int gx, int gy) {
    if (gx == ml21_gx && gy == ml21_gy && ml21_order) return;
    int side = 1, s = 0;
    while (side < gx || side < gy) { side <<= 1; s++; }
    size_t need = (size_t)gx * gy;
    if (need > ml21_order_cap) {
        if (ml21_order) cudaFree(ml21_order);
        ml21_order_cap = need + need / 2;
        cudaMalloc(&ml21_order, ml21_order_cap * 4);
    }
    std::vector<int> h_order;
    h_order.reserve(need);
    for (unsigned d = 0; d < (unsigned)side * side && (int)h_order.size() < (int)need; d++) {
        int x, y;
        ml21_hilbert_d2xy(s, d, &x, &y);
        if (x < gx && y < gy) h_order.push_back(y * gx + x);
    }
    cudaMemcpy(ml21_order, h_order.data(), need * 4, cudaMemcpyHostToDevice);
    ml21_gx = gx; ml21_gy = gy;
}

static bool ml21_smem_configured = false;

// Grow-on-demand z workspace (T*R floats): the bench and harness call
// solve() repeatedly, so the per-call malloc/free pair is pure overhead
// (the round-09 NEGLIGIBLE verdict was measured at the 4.289 ms wall).
static float* ml21_z = nullptr;
static long long ml21_z_cap = 0;

// sm_121 dispatch: 3xTF32 tensor base GEMM for the large-shape gate (the
// perf shape and every big request); the exact fp32 CUDA-core path for
// everything else. The LoRA kernels (lora1/lora2) always run — the base
// GEMM fully writes y first either way, so the read-modify-write stays
// safe.
extern "C" void solve(const float* x, const float* W, const float* A, const float* B,
                      const int* adapter_ids, float* y, int T, int K, int N, int R, int L,
                      float scale) {
    if (T >= ML21_BM && N >= ML21_BN && K >= ML21_BK) {
        size_t smem_bytes = (size_t)ML21_STAGES *
                            (ML21_BM * ML21_BK + ML21_BK * ML21_B_STRIDE) * sizeof(float);
        if (!ml21_smem_configured) {
            cudaFuncSetAttribute(ml21_tensor_kernel,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int)smem_bytes);
            ml21_smem_configured = true;
        }
        dim3 grid((N + ML21_BN - 1) / ML21_BN, (T + ML21_BM - 1) / ML21_BM);
        ml21_ensure_hilbert_order(grid.x, grid.y);
        ml21_tensor_kernel<<<grid, 256, smem_bytes>>>(x, W, y, T, N, K, ml21_order);
        cudaDeviceSynchronize();
    } else {
        dim3 block(16, 16);
        dim3 grid((N + BN - 1) / BN, (T + BM - 1) / BM);
        mm_regblock_kernel<<<grid, block>>>(x, W, y, T, N, K);
        cudaDeviceSynchronize();
    }
    // LoRA passes: z workspace cached grow-on-demand
    long long ztotal = (long long)T * R;
    if (ml21_z_cap < ztotal) {
        if (ml21_z) cudaFree(ml21_z);
        cudaMalloc(&ml21_z, (size_t)ztotal * 4);
        ml21_z_cap = ztotal;
    }
    int threads = 256;
    lora1_kernel<<<(T * R + threads - 1) / threads, threads>>>(
        x, A, adapter_ids, ml21_z, T, K, R);
    lora2_kernel<<<(T * N + threads - 1) / threads, threads>>>(
        ml21_z, B, adapter_ids, y, T, N, R, scale);
    cudaDeviceSynchronize();
}
