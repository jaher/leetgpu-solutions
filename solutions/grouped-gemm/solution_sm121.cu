// =====================================================================================
// grouped-gemm (LeetGPU #99, medium) — GB10 (sm_121) variant.
// C[offsets[g]:offsets[g+1]] = A[offsets[g]:offsets[g+1]] @ B[g]; groups may
// be empty. A (M_total, K), B (G, K, N), offsets (G+1) int32. Perf shape:
// G=8, M_total=8192, K=1024, N=2048 — 34.4 GFLOP, unbalanced routing.
//
// ROUND-21 TENSOR PATH — 3xTF32 mma.sync m16n8k8 on the host-built tile
// schedule. The shipped CUDA-core regblock (64x64, 4x4/thread) runs the
// perf shape at 6.6 TFLOPS; the dense-GEMM tensor machinery
// (matrix-multiplication / fused-gate-up-silu) reaches 13.3-13.5 TF on
// this box. The grouped structure needs NO new kernel math: the schedule
// already resolves each block's (group, row-range) with three int loads,
// so the tensor kernel is the dense 128x128 tile kernel with
//   - A rows staged from [m0, mend) zero-padded (the mend guard),
//   - B staged from B + g*K*N (the group's weight matrix),
//   - the epilogue row-guarded by mend.
// Everything else (BK=32 k-block, 2-stage cp.async pipeline, XOR-swizzled
// A, +8-padded B, fragment layouts, correction-merge-per-k-block) is the
// proven matrix-multiplication design.
//
// ACCURACY (tolerance gate, probed FIRST): harness bar 1e-4 + 1e-4*|ref|
// against an fp32-sequential reference on [-1,1] uniform data — a
// PATH-MATCH bar (the swiglu-mlp-block class). Probes (/tmp/gg21,
// emulated split arithmetic vs both the fp32-seq reference and a double
// reference):
//   plain tf32: 74-75% of cells BAD, worst err/bar 56-160x across
//     K=512/1024/2048/4096 — catastrophically out.
//   3xTF32 (hi = tf32(x), lo = x - hi; C = Ah*Bh + Ah*Bl + Al*Bh,
//     corrections merged once per k8-chunk): 0 bad cells at EVERY probed
//     shape; worst err/bar 0.07-0.52 — the same class as the fp32-seq
//     accumulation noise itself (which measures 0.05-0.58 vs double).
//     The residual error is the mma k-grouping reassociation, identical
//     in kind to the reference's own sequential rounding.
//   Exact perf-shape grouped geometry probe (G=8 unbalanced routing,
//     3686 sampled cells incl. group-boundary rows): 0 bad, worst
//     err/bar 0.129 vs fp32-seq; 0/388 vs double (worst 0.116).
//
// DISPATCH: tensor path when the schedule is big enough to fill the GPU
// and the shape admits the tiles (row-tiles * col-tiles >= 64, i.e.
// multiple waves on 48 SMs, and K/N such that the zero-padded edge
// strips are the exception, not the rule — K%4==0 && N%4==0 for the
// cp.async alignment, plus M-row tiles >= 128 rows each so the mend
// strip is one tile per group boundary). Everything else — the whole
// harness edge suite (tiny, non-pow2, mixed-empty shapes) — takes the
// exact fp32 CUDA-core regblock (grouped_gemm_cuda_core_solve).
// sm_90/sm_100 keep the CUDA-core path entirely (mma.sync tf32 PTX is
// ptxas-rejected there).
// =====================================================================================
#include "solution_common.cuh"

#include <cuda_runtime.h>

#define GG_BM 128
#define GG_BN 128
#define GG_BK 32
#define GG_STAGES 2
// B tile [k][n], n fastest; the +8 pad spreads the fragment-load bank
// pattern (stride 136: banks (8k + 8f + g) % 32, all 32 distinct) while
// keeping every 16B cp.async vector aligned (544 = 34*16).
#define GG_B_STRIDE (GG_BN + 8)

__device__ __forceinline__ float gg_to_tf32(float x) {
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
__device__ __forceinline__ void gg_mma_tf32(float* d, const float* a, const float* b,
                                           const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// Tensor kernel: grid.x = schedule entries (row tiles), grid.y = N tiles.
// Each block: 128 rows of ONE group (schedule-resolved g/m0/mend) x 128
// output columns; 256 threads = 8 warps, one 16-row band each, 16
// m16n8 column fragments. A rows beyond mend stage as ZERO (their
// accumulators compute garbage-free zeros that the epilogue never
// stores); B rows beyond K / columns beyond N stage as zero likewise.
__global__ void __launch_bounds__(256)
gg_tensor_kernel(const float* __restrict__ A, const float* __restrict__ B,
                 const int* __restrict__ sched, float* __restrict__ C, int K, int N) {
    extern __shared__ float smem[];
    float* A_s = smem;                                   // [2][128][32] XOR-swizzled cols
    float* B_s = smem + GG_STAGES * GG_BM * GG_BK;       // [2][32][136]

    const int g_row = sched[blockIdx.x * 3];
    const int m0 = sched[blockIdx.x * 3 + 1];
    const int mend = sched[blockIdx.x * 3 + 2];
    const float* Bg = B + (size_t)g_row * K * N;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int col0 = blockIdx.y * GG_BN;
    const int g = lane >> 2, t = lane & 3;

    // 16 accumulator fragments per warp = 16 columns x 16 rows = the warp's
    // 16x128 output band. 64 registers of accumulator state.
    float c[16][4];
    #pragma unroll
    for (int f = 0; f < 16; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) c[f][e] = 0.0f;

    const int nkblk = (K + GG_BK - 1) / GG_BK;

    // --- staging: global -> shared via cp.async, 2-stage software pipeline.
    // A rows come from [m0, mend) of the GLOBAL A (zero beyond mend);
    // B rows from Bg (group weights). Full-tile fast path needs the whole
    // 16B vector in-bounds AND 16B-aligned: A rows advance K floats and B
    // rows N floats, so K%4 and N%4 gate the fast path (the dispatch only
    // sends such shapes here, but the guard stays for safety).
    auto stage_ab = [&](int stage, int k0) {
        float* dstA = A_s + stage * GG_BM * GG_BK;
        float* dstB = B_s + stage * GG_BK * GG_B_STRIDE;
        bool a_full = ((k0 + GG_BK) <= K) && ((K & 3) == 0);
        bool b_full = ((k0 + GG_BK) <= K) && ((col0 + GG_BN) <= N) && ((N & 3) == 0);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int idx = tid + j * 256;
            {   // A[m][k] vector of 4 consecutive k; XOR swizzle on store
                int m = idx >> 3, k4 = (idx & 7) * 4;
                int gm = m0 + m, gk = k0 + k4;
                unsigned daddr = (unsigned)__cvta_generic_to_shared(
                    dstA + m * GG_BK + (k4 ^ ((m & 3) << 3)));
                if (a_full && gm < mend) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(A + (size_t)gm * K + gk));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int k = k4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(
                            dstA + m * GG_BK + (k ^ ((m & 3) << 3)));
                        float v = (gm < mend && k0 + k < K) ? A[(size_t)gm * K + k0 + k] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            }
            {   // B[k][n] vector of 4 consecutive n (group weights)
                int k = idx >> 5, n4 = (idx & 31) * 4;
                int gk = k0 + k, gn = col0 + n4;
                unsigned daddr = (unsigned)__cvta_generic_to_shared(
                    dstB + k * GG_B_STRIDE + n4);
                if (b_full) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(Bg + (size_t)gk * N + gn));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int n = n4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(
                            dstB + k * GG_B_STRIDE + n);
                        float v = (gn + q < N && gk < K) ? Bg[(size_t)gk * N + gn + q] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            }
        }
        // One commit_group per stage: the wait below counts groups, so every
        // path here (including the empty fallbacks) must commit exactly once.
        asm volatile("cp.async.commit_group;\n");
    };

    // Prologue: fill stage 0 so the main loop can consume it while stage 1
    // is in flight. Empty commits keep the group count consistent when the
    // k-range is shorter than the pipeline.
    #pragma unroll
    for (int s = 0; s < GG_STAGES - 1; s++) {
        if (s < nkblk) stage_ab(s, s * GG_BK);
        else asm volatile("cp.async.commit_group;\n");
    }

    for (int kb = 0; kb < nkblk; kb++) {
        int stage = kb % GG_STAGES;
        const float* sA = A_s + stage * GG_BM * GG_BK;
        const float* sB = B_s + stage * GG_BK * GG_B_STRIDE;
        asm volatile("cp.async.wait_group %0;\n" :: "n"(GG_STAGES - 2));
        __syncthreads();

        int next_kb = kb + GG_STAGES - 1;
        if (next_kb < nkblk) stage_ab(next_kb % GG_STAGES, next_kb * GG_BK);

        // A fragments are f-INDEPENDENT: load the 4 k8-chunks once per
        // k-block, reuse across all 16 column fragments.
        const int m0w = warp * 16 + g;
        float A_all[4][4];
        {
            #pragma unroll
            for (int ks = 0; ks < GG_BK; ks += 8) {
                // un-swizzle: physical column = logical k ^ ((row&3)<<3)
                int sw0 = (m0w & 3) << 3, sw8 = ((m0w + 8) & 3) << 3;
                A_all[ks >> 3][0] = sA[m0w * GG_BK + (ks + t) ^ sw0];
                A_all[ks >> 3][1] = sA[(m0w + 8) * GG_BK + (ks + t) ^ sw8];
                A_all[ks >> 3][2] = sA[m0w * GG_BK + (ks + t + 4) ^ sw0];
                A_all[ks >> 3][3] = sA[(m0w + 8) * GG_BK + (ks + t + 4) ^ sw8];
            }
        }
        #pragma unroll
        for (int f = 0; f < 16; f++) {
            // correction accumulators live OUTSIDE the ks loop and merge ONCE
            // per k-block — per-chunk merging double-counts them (the T52
            // trap; matrix-multiplication measured it as a
            // 1.04x-of-tolerance failure).
            float t1[4] = {0,0,0,0}, t2[4] = {0,0,0,0};
            int n0 = f * 8 + g;
            #pragma unroll
            for (int ks = 0; ks < GG_BK; ks += 8) {
                float braw[2];
                const float* araw = A_all[ks >> 3];
                braw[0] = sB[(ks + t) * GG_B_STRIDE + n0];
                braw[1] = sB[(ks + t + 4) * GG_B_STRIDE + n0];
                // tf32 hi/lo split in registers: hi = tf32(x) (11-bit
                // mantissa), lo = x - hi captures the next ~13 bits. Total
                // per-product error ~2^-21 relative — fp32-class.
                float ah[4], al[4], bh[2], bl[2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = gg_to_tf32(araw[e]); al[e] = araw[e] - ah[e]; }
                #pragma unroll
                for (int e = 0; e < 2; e++) { bh[e] = gg_to_tf32(braw[e]); bl[e] = braw[e] - bh[e]; }
                gg_mma_tf32(c[f], ah, bh, c[f]);   // Ah*Bh  (main product)
                gg_mma_tf32(t1, ah, bl, t1);       // Ah*Bl  (correction 1)
                gg_mma_tf32(t2, al, bh, t2);       // Al*Bh  (correction 2)
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) c[f][e] += t1[e] + t2[e];
        }
        __syncthreads();
    }

    // --- epilogue: direct stores (each output element has exactly one
    // writer). Row guard = mend (rows beyond the group are NEVER written);
    // column guard = N. Adjacent-pair rule in every branch (the
    // zero-column rule: EVERY branch stores both members of a d-pair).
    #pragma unroll
    for (int f = 0; f < 16; f++) {
        int gm = m0 + warp * 16 + g;
        int gn = col0 + f * 8 + t * 2;
        if (gm < mend && gn + 1 < N) {
            asm volatile("st.global.v2.f32 [%0], {%1,%2};\n"
                         :: "l"(C + (size_t)gm * N + gn), "f"(c[f][0]), "f"(c[f][1]));
        } else if (gm < mend && gn < N) {
            C[(size_t)gm * N + gn] = c[f][0];
        }
        int gm2 = gm + 8;
        if (gm2 < mend && gn + 1 < N) {
            asm volatile("st.global.v2.f32 [%0], {%1,%2};\n"
                         :: "l"(C + (size_t)gm2 * N + gn), "f"(c[f][2]), "f"(c[f][3]));
        } else if (gm2 < mend && gn < N) {
            C[(size_t)gm2 * N + gn] = c[f][2];
        }
    }
}

static bool gg_smem_configured = false;

// A, B, group_offsets, C are device pointers
extern "C" void solve(const float* A, const float* B, const int* group_offsets, float* C, int G,
                      int M_total, int K, int N) {
    // Build the 128-row-tile schedule once; the gate below decides which
    // kernel consumes it (the CUDA-core path builds its own 64-row schedule
    // when it handles the call).
    int* d_sched = nullptr;
    int ntiles = 0;
    grouped_gemm_build_sched(group_offsets, G, M_total, GG_BM, &d_sched, &ntiles);
    int n_col_tiles = (N + GG_BN - 1) / GG_BN;

    // Tensor gate: enough tiles to fill the GPU (>= 64 blocks = ~1.3 waves
    // on 48 SMs at the 1-block/SM smem occupancy) AND the cp.async
    // alignment holds (K, N multiples of 4). The perf shape (8 groups,
    // ~1024 rows each, N=2048) gives 64 row-tiles x 16 col-tiles = 1024
    // blocks; every harness edge case (tiny, non-pow2, mixed-empty) falls
    // through to the exact CUDA-core regblock.
    if (ntiles >= 4 && (long long)ntiles * n_col_tiles >= 64 && (K & 3) == 0 &&
        (N & 3) == 0 && K >= GG_BK && N >= GG_BN) {
        size_t smem_bytes = (size_t)GG_STAGES *
                            (GG_BM * GG_BK + GG_BK * GG_B_STRIDE) * sizeof(float);
        if (!gg_smem_configured) {
            // 66 KB exceeds the 48 KB default — opt in once per process
            // (under the GB10's 99 KB optin cap).
            cudaFuncSetAttribute(gg_tensor_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)smem_bytes);
            gg_smem_configured = true;
        }
        dim3 grid(ntiles, n_col_tiles);
        gg_tensor_kernel<<<grid, 256, smem_bytes>>>(A, B, d_sched, C, K, N);
        cudaDeviceSynchronize();
        cudaFree(d_sched);
        return;
    }
    cudaFree(d_sched);
    grouped_gemm_cuda_core_solve(A, B, group_offsets, C, G, M_total, K, N);
}
