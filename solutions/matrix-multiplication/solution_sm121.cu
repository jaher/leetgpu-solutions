// =====================================================================================
// matrix-multiplication (LeetGPU #2) — GB10 (sm_121) variant.
// C(M,K) = A(M,N) * B(N,K), fp32 row-major. NOTE THE PROBLEM'S NAMING:
// N is the INNER (contraction) dimension, K the output width — opposite of
// BLAS convention. Perf shape 8192 x 6144 x 4096.
//
// ACCURACY CONTRACT: atol=rtol=1e-4 against an fp32-accumulated reference.
// Plain TF32 tensor cores lose ~1e-3 (10-bit mantissa on the inputs) and
// FAIL. The winning scheme is 3xTF32 split-precision (T52): split every
// input x into hi = tf32(x) and lo = x - hi (both tf32-exact), then
//
//     C = Ah*Bh + Ah*Bl + Al*Bh
//
// — three tensor-core passes whose total per-product error is ~2^-21
// relative instead of tf32's 2^-11. Measured: corner err 2.9e-5 (fp64
// reference) vs the 1e-4 bar; plain-tf32 measured 1e-3-class on the same
// data. WGMMA/tcgen05 are not compilable on this toolchain (ptxas rejects
// them for sm_90/sm_100 — verified 2026-11-29/12-01); mma.sync m16n8k8
// tf32 is the densest tensor instruction available here.
//
// STRUCTURE: 128x128 output tile per block, 8 warps (one 16-row band each,
// 16 m16n8 column fragments per warp), BK=32 k-block, cp.async 3-stage
// software pipeline. Current standing: 30.9-31.6 ms / 13.0-13.4 TFLOPS at
// the perf shape vs cuBLAS SGEMM 24.28 ms / 16.98 (ratio 0.78x; was 0.56x
// when this round started). See transcript.md for every variant tried.
// =====================================================================================
#include <cuda_runtime.h>
#include <cstdlib>

// ---- tiling constants ---------------------------------------------------------------
// 128x128 tile: largest square tile whose 3-stage pipeline fits the GB10's
// 99 KB dynamic-smem optin cap (3 * (128*32 + 32*136) * 4B = exactly 99.0 KB).
// 256-wide tiles need > 99 KB at BK=32 x 3 stages — measured as a dead end
// (the launch silently fails past the cap).
// BK=32: 4 k8 mma-chunks per stage; deeper stages measured worse (4-stage
// BK=16 = 37.1 ms — less k-depth per pipeline slot), shallower wastes
// the pipeline.
#define MM_BM 128
#define MM_BN 128
#define MM_BK 32
#define MM_STAGES 3
// B tile is [k][n] with n fastest; the +8 pad spreads the fragment-load bank
// pattern. Fragment loads read B[(ks+t)][f*8+g] for lanes (t,g): with stride
// 128 the bank index would be (8f+g)%32 for ALL t — a 4-way conflict across
// the four t-lanes; with 136 the row stride contributes 8 per t, giving
// banks 8t+8f+g — all 32 distinct. (The pad also keeps every 16B vector
// aligned: 136*4 = 544 = 34*16.)
// A tile padding does NOT work the same way: stride 33/36 breaks the 16B
// alignment of the vector cp.async writes (m*33*4 is not a multiple of 16B
// — measured as an illegal-instruction crash). A uses an in-row XOR swizzle
// instead (see the consume loop).
#define MM_B_STRIDE (MM_BN + 8)     // 136

// tf32 conversion: cvt.rna.tf32.f32 with round-to-nearest. The .b32-register
// form is REQUIRED on sm_90/sm_100 (a bare float-register cvt fails ptxas
// with "arguments mismatch" there); sm_121 accepts both, this form everywhere.
__device__ __forceinline__ float to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}

// mma.sync m16n8k8 tf32: D = A(16x8) * B(8x8) + C, fp32 accumulate.
// Fragment layouts (verified with single-1 delta probes — uniform data HIDES
// row/col swaps, so probe with deltas):
//   A: lane l holds a[0..3]: a0=(g,t) a1=(g+8,t) a2=(g,t+4) a3=(g+8,t+4)
//      with g = l>>2, t = l&3
//   B: lane l holds b[0..1]: b0=(t,g) b1=(t+4,g)   [k-major rows, n = g]
//   D: lane l holds d[0..3]: d0=(g, 2t) d1=(g, 2t+1) d2=(g+8, 2t) d3=(g+8, 2t+1)
__device__ __forceinline__ void mma_tf32(float* d, const float* a, const float* b, const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// =====================================================================================
// split-K kernel: computes the partial product over [k_begin, k_end) and
// atomicAdds it into C (the caller pre-zeroes C once per solve()).
// Only used when the tile grid underfills the GPU (see the picker in solve()).
// =====================================================================================
__global__ void __launch_bounds__(256)
mm_kernel(const float* __restrict__ A, const float* __restrict__ B,
          float* __restrict__ C, int M, int N, int K,
          int k_begin, int k_end, float* /*unused*/, int kper) {
    // ROUND-27: single-launch split-K. When k_begin < 0 the k-range is derived
    // from blockIdx.z (grid.z = sk), so all sk reduction ranges run in ONE
    // launch instead of sk sequential underfilled ones — the wide-short / 512^3
    // shapes are 0.33-wave (16 blocks) with a long reduction (N up to 8192), so
    // the sequential form left the GPU 2/3 idle and paid sk launch latencies.
    // Existing callers pass k_begin >= 0 (unchanged). kper <= 0 means whole-K.
    if (k_begin < 0) {
        // The reduction dimension is the kernel's N parameter (A's column
        // stride / B's row count) — k_begin/k_end range over it, NOT over the
        // output-column count K. Clamping to K truncated the sum on wide shapes
        // (N=8192, K=512) to 1/16 of the reduction (probe: |solve-fp64| 246 vs
        // fp32-sequential 6e-4). Clamp to N.
        k_begin = blockIdx.z * kper;
        k_end = min(k_begin + kper, N);
        if (k_begin > k_end) k_end = k_begin;   // empty slice (sk*kper > N): nkblk = 0
    }
    extern __shared__ float smem[];
    float* A_s = smem;                                   // [MM_STAGES][128][32] (XOR-swizzled cols)
    float* B_s = smem + MM_STAGES * MM_BM * MM_BK;       // [MM_STAGES][32][136]

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.y * MM_BM;
    const int col0 = blockIdx.x * MM_BN;
    const int g = lane >> 2, t = lane & 3;

    // 16 accumulator fragments per warp = 16 columns x 16 rows = the warp's
    // 16x128 output band. 64 registers of accumulator state — the reason
    // 256 threads/block is the right occupancy point.
    float c[16][4];
    #pragma unroll
    for (int f = 0; f < 16; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) c[f][e] = 0.0f;

    const int nkblk = (k_end - k_begin + MM_BK - 1) / MM_BK;

    // --- staging: global -> shared via cp.async, 3-stage software pipeline ---
    // Each thread moves 4 vec4s per tile (16 elements): A rows copy 4
    // consecutive k (k-fast), B rows 4 consecutive n (n-fast) — 4x fewer copy
    // instructions than the per-element 4B form (measured 39.5 -> 33.6 ms).
    // 16B cp.async requires BOTH addresses 16B-aligned: k offsets must be
    // multiples of 4 floats (why split-K ranges are BK-granular) and the smem
    // row strides too (why A cannot be padded — see MM_B_STRIDE note above).
    // Boundary tiles take a scalar per-element edge path INSIDE THE SAME
    // LAUNCH (T59: the remainder is handled by the threads that own it — no
    // second kernel, no whole-tile fallback).
    auto stage_ab = [&](int stage, int k0) {
        float* dstA = A_s + stage * MM_BM * MM_BK;
        float* dstB = B_s + stage * MM_BK * MM_B_STRIDE;
        const int vecs = 4;   // 16 elements per thread per tile (4096/256)
        // Fast path when this thread's whole 16B row-span is in-bounds AND the
        // global row strides keep every cp.async address 16B-aligned: A rows
        // advance by N floats, B rows by K floats — if either is not a
        // multiple of 4, an in-bounds load can still be misaligned (found via
        // the bench harness on 511x509x513: K=513 → B rows off 16B → the old
        // b_full-only guard took cp.async and faulted with "misaligned
        // address"). The scalar edge path handles those shapes correctly.
        bool a_full = (row0 + MM_BM <= M) && ((k0 + MM_BK) <= k_end) && ((N & 3) == 0);
        bool b_full = (col0 + MM_BN <= K) && ((k0 + MM_BK) <= k_end) && ((K & 3) == 0);
        #pragma unroll
        for (int j = 0; j < vecs; j++) {
            int idx = tid + j * 256;          // element index within the tile
            {   // A[m][k] vector of 4 consecutive k
                int m = idx >> 3, k4 = (idx & 7) * 4;   // 8 vec4 per 32-wide row
                int gm = row0 + m, gk = k0 + k4;
                // XOR swizzle: store column k4 ^ ((m&3)<<3). Spreads the
                // fragment-load banks (below) without padding the stride.
                unsigned daddr = (unsigned)__cvta_generic_to_shared(dstA + m * MM_BK + (k4 ^ ((m & 3) << 3)));
                if (a_full) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(A + (size_t)gm * N + gk));
                } else {
                    // edge strip: scalar per element (same launch)
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int k = k4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(dstA + m * MM_BK + (k ^ ((m & 3) << 3)));
                        float v = (gm < M && k0 + k < k_end) ? A[(size_t)gm * N + k0 + k] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            }
            {   // B[k][n] vector of 4 consecutive n
                int k = idx >> 5, n4 = (idx & 31) * 4;  // 32 vec4 per 128-wide row
                int gk = k0 + k, gn = col0 + n4;
                unsigned daddr = (unsigned)__cvta_generic_to_shared(dstB + k * MM_B_STRIDE + n4);
                if (b_full) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(B + (size_t)gk * K + gn));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int n = n4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(dstB + k * MM_B_STRIDE + n);
                        float v = (gn + q < K && gk < k_end) ? B[(size_t)gk * K + gn + q] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            }
        }
        // One commit_group per stage: the wait below counts groups, so every
        // path here (including the empty fallbacks) must commit exactly once.
        asm volatile("cp.async.commit_group;\n");
    };

    // Prologue: fill stages 0..1 so the main loop can consume stage 0 while
    // stage 1 is in flight and stage 2 is being filled. When the k-range is
    // shorter than the prologue, commit EMPTY groups to keep the group count
    // (and therefore wait_group's arithmetic) consistent.
    #pragma unroll
    for (int s = 0; s < MM_STAGES - 1; s++) {
        if (s < nkblk) stage_ab(s, k_begin + s * MM_BK);
        else asm volatile("cp.async.commit_group;\n");
    }

    for (int kb = 0; kb < nkblk; kb++) {
        int stage = kb % MM_STAGES;
        const float* sA = A_s + stage * MM_BM * MM_BK;
        const float* sB = B_s + stage * MM_BK * MM_B_STRIDE;
        // wait until at most MM_STAGES-2 groups are outstanding = the stage
        // we are about to consume is complete (the one being filled may stay
        // in flight)
        asm volatile("cp.async.wait_group %0;\n" :: "n"(MM_STAGES - 2));
        __syncthreads();

        // refill the stage that is now MM_STAGES-1 behind the consumer —
        // issued BEFORE the mma work so the copy engine overlaps compute
        int next_kb = kb + MM_STAGES - 1;
        if (next_kb < nkblk) stage_ab(next_kb % MM_STAGES, k_begin + next_kb * MM_BK);

        // --- consume: 4 k8-chunks per stage; fragments from smem ------------
        const int m0 = warp * 16 + g;
        // A fragments are f-INDEPENDENT: their values depend on (warp row,
        // k-chunk, lane) but NOT on the column fragment f — load all 4
        // ks-chunks once per k-block and reuse across the 16 column
        // fragments (4x fewer A smem loads per k-block; measured 31.6 ->
        // 30.8 ms).
        float A_all[4][4];
        {
            #pragma unroll
            for (int ks = 0; ks < MM_BK; ks += 8) {
                // un-swizzle: physical column = logical k ^ ((row&3)<<3).
                // Lane (g,t) reads bank (m*32 + swizzled k) % 32 — the XOR
                // makes rows m and m+4 land in different bank phases, which
                // is what kills the 4-way conflict (measured 33.6 -> 31.6 ms;
                // padding the stride instead breaks cp.async 16B alignment).
                int sw0 = (m0 & 3) << 3, sw8 = ((m0 + 8) & 3) << 3;
                A_all[ks >> 3][0] = sA[m0 * MM_BK + (ks + t) ^ sw0];
                A_all[ks >> 3][1] = sA[(m0 + 8) * MM_BK + (ks + t) ^ sw8];
                A_all[ks >> 3][2] = sA[m0 * MM_BK + (ks + t + 4) ^ sw0];
                A_all[ks >> 3][3] = sA[(m0 + 8) * MM_BK + (ks + t + 4) ^ sw8];
            }
        }
        #pragma unroll
        for (int f = 0; f < 16; f++) {
            // correction accumulators live OUTSIDE the ks loop and merge ONCE
            // per k-block — per-chunk merging double-counts them (the T52
            // trap; measured as a 1.04x-of-tolerance failure at 128x64x96)
            float t1[4] = {0,0,0,0}, t2[4] = {0,0,0,0};
            int n0 = f * 8 + g;
            #pragma unroll
            for (int ks = 0; ks < MM_BK; ks += 8) {
                float braw[2];
                const float* araw = A_all[ks >> 3];
                braw[0] = sB[(ks + t) * MM_B_STRIDE + n0];
                braw[1] = sB[(ks + t + 4) * MM_B_STRIDE + n0];
                // tf32 hi/lo split in registers: hi = tf32(x) (11-bit
                // mantissa), lo = x - hi captures the next ~13 bits. The
                // hi pass runs in the main accumulator; the two correction
                // passes accumulate separately and merge ONCE per k-block.
                float ah[4], al[4], bh[2], bl[2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = to_tf32(araw[e]); al[e] = araw[e] - ah[e]; }
                #pragma unroll
                for (int e = 0; e < 2; e++) { bh[e] = to_tf32(braw[e]); bl[e] = braw[e] - bh[e]; }
                mma_tf32(c[f], ah, bh, c[f]);       // Ah*Bh  (main product)
                mma_tf32(t1, ah, bl, t1);           // Ah*Bl  (correction 1)
                mma_tf32(t2, al, bh, t2);           // Al*Bh  (correction 2)
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) c[f][e] += t1[e] + t2[e];
        }
        __syncthreads();
    }

    // --- epilogue: atomicAdd partials (split-K safe; C pre-zeroed by caller)
    // Each lane owns output columns gn = col0 + f*8 + t*2 AND gn+1 (the d0/d1
    // fragment pair) for rows g and g+8. BOTH columns must be written in
    // every branch — the original version stored only c[f][0]/c[f][2] in the
    // scalar fallback, silently dropping every odd column (the zero-column
    // bug in the 3x3 debug case: column 1 never written). When adding a
    // fast path, keep the pairing: d0/d1 and d2/d3 are adjacent-column pairs.
    #pragma unroll
    for (int f = 0; f < 16; f++) {
        int gm = row0 + warp * 16 + g;
        int gn = col0 + f * 8 + t * 2;
        if (gm < M && gn + 1 < K) {
            atomicAdd(&C[(size_t)gm * K + gn], c[f][0]);
            atomicAdd(&C[(size_t)gm * K + gn + 1], c[f][1]);
        } else if (gm < M && gn < K) {
            atomicAdd(&C[(size_t)gm * K + gn], c[f][0]);
        }
        int gm2 = gm + 8;
        if (gm2 < M && gn + 1 < K) {
            atomicAdd(&C[(size_t)gm2 * K + gn], c[f][2]);
            atomicAdd(&C[(size_t)gm2 * K + gn + 1], c[f][3]);
        } else if (gm2 < M && gn < K) {
            atomicAdd(&C[(size_t)gm2 * K + gn], c[f][2]);
        }
    }
}

// =====================================================================================
// whole-K kernel: the fast path when the tile grid fills the GPU. Identical
// pipeline to mm_kernel; differs only in the k-range (always [0, N)) and the
// epilogue — direct vectorized stores instead of atomicAdd (each output
// element has exactly one writer, so the atomics would be pure overhead).
// =====================================================================================
__global__ void __launch_bounds__(256)
mm_kernel_sk1(const float* __restrict__ A, const float* __restrict__ B,
              float* __restrict__ C, int M, int N, int K) {
    extern __shared__ float smem[];
    float* A_s = smem;
    float* B_s = smem + MM_STAGES * MM_BM * MM_BK;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.y * MM_BM;
    const int col0 = blockIdx.x * MM_BN;
    const int g = lane >> 2, t = lane & 3;

    float c[16][4];
    #pragma unroll
    for (int f = 0; f < 16; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) c[f][e] = 0.0f;

    const int nkblk = (N + MM_BK - 1) / MM_BK;

    // staging: same 16B-vector pipeline as mm_kernel (see that comment block
    // for the alignment/edge-strip details)
    auto stage_ab = [&](int stage, int k0) {
        float* dstA = A_s + stage * MM_BM * MM_BK;
        float* dstB = B_s + stage * MM_BK * MM_B_STRIDE;
        // Same 16B-alignment rule as mm_kernel: odd N/K row strides break the
        // cp.async alignment even when the span is in-bounds (511x509x513 fault).
        bool a_full = (row0 + MM_BM <= M) && ((k0 + MM_BK) <= N) && ((N & 3) == 0);
        bool b_full = (col0 + MM_BN <= K) && ((k0 + MM_BK) <= N) && ((K & 3) == 0);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int idx = tid + j * 256;
            {
                int m = idx >> 3, k4 = (idx & 7) * 4;
                int gm = row0 + m, gk = k0 + k4;
                unsigned daddr = (unsigned)__cvta_generic_to_shared(dstA + m * MM_BK + (k4 ^ ((m & 3) << 3)));
                if (a_full) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(A + (size_t)gm * N + gk));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int k = k4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(dstA + m * MM_BK + (k ^ ((m & 3) << 3)));
                        float v = (gm < M && k0 + k < N) ? A[(size_t)gm * N + k0 + k] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            }
            {
                int k = idx >> 5, n4 = (idx & 31) * 4;
                int gk = k0 + k, gn = col0 + n4;
                unsigned daddr = (unsigned)__cvta_generic_to_shared(dstB + k * MM_B_STRIDE + n4);
                if (b_full) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(B + (size_t)gk * K + gn));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int n = n4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(dstB + k * MM_B_STRIDE + n);
                        float v = (gn + q < K && gk < N) ? B[(size_t)gk * K + gn + q] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    #pragma unroll
    for (int s = 0; s < MM_STAGES - 1; s++) {
        if (s < nkblk) stage_ab(s, s * MM_BK);
        else asm volatile("cp.async.commit_group;\n");
    }

    for (int kb = 0; kb < nkblk; kb++) {
        int stage = kb % MM_STAGES;
        const float* sA = A_s + stage * MM_BM * MM_BK;
        const float* sB = B_s + stage * MM_BK * MM_B_STRIDE;
        asm volatile("cp.async.wait_group %0;\n" :: "n"(MM_STAGES - 2));
        __syncthreads();

        int next_kb = kb + MM_STAGES - 1;
        if (next_kb < nkblk) stage_ab(next_kb % MM_STAGES, next_kb * MM_BK);

        const int m0 = warp * 16 + g;
        float A_all[4][4];
        {
            #pragma unroll
            for (int ks = 0; ks < MM_BK; ks += 8) {
                int sw0 = (m0 & 3) << 3, sw8 = ((m0 + 8) & 3) << 3;
                A_all[ks >> 3][0] = sA[m0 * MM_BK + (ks + t) ^ sw0];
                A_all[ks >> 3][1] = sA[(m0 + 8) * MM_BK + (ks + t) ^ sw8];
                A_all[ks >> 3][2] = sA[m0 * MM_BK + (ks + t + 4) ^ sw0];
                A_all[ks >> 3][3] = sA[(m0 + 8) * MM_BK + (ks + t + 4) ^ sw8];
            }
        }
        #pragma unroll
        for (int f = 0; f < 16; f++) {
            float t1[4] = {0,0,0,0}, t2[4] = {0,0,0,0};
            int n0 = f * 8 + g;
            #pragma unroll
            for (int ks = 0; ks < MM_BK; ks += 8) {
                float braw[2];
                const float* araw = A_all[ks >> 3];
                braw[0] = sB[(ks + t) * MM_B_STRIDE + n0];
                braw[1] = sB[(ks + t + 4) * MM_B_STRIDE + n0];
                float ah[4], al[4], bh[2], bl[2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = to_tf32(araw[e]); al[e] = araw[e] - ah[e]; }
                #pragma unroll
                for (int e = 0; e < 2; e++) { bh[e] = to_tf32(braw[e]); bl[e] = braw[e] - bh[e]; }
                mma_tf32(c[f], ah, bh, c[f]);
                mma_tf32(t1, ah, bl, t1);
                mma_tf32(t2, al, bh, t2);
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) c[f][e] += t1[e] + t2[e];
        }
        __syncthreads();
    }

    // epilogue: direct stores, vectorized when K is even.
    // st.global.v2.f32 needs 8B alignment: (gm*K + gn) is even iff K is even
    // (gn is always even). Odd-K shapes take the scalar path.
    // THE ZERO-COLUMN RULE (bug fixed 2026-12-01): each lane owns the
    // ADJACENT-PAIR (gn, gn+1) — c[f][0] and c[f][1] are a pair, c[f][2] and
    // c[f][3] are a pair. The scalar fallback must store BOTH elements of
    // each pair under its `gn + 1 < K` guard; storing only the even column
    // silently zeroes every odd column on odd-K shapes (the 3x3 case wrote
    // columns 0 and 2 and never 1). Any fast-path epilogue must keep the
    // pairing in ALL branches.
    const bool v2_ok = ((K & 1) == 0);
    #pragma unroll
    for (int f = 0; f < 16; f++) {
        int gm = row0 + warp * 16 + g;
        int gn = col0 + f * 8 + t * 2;
        if (v2_ok && gm < M && gn + 1 < K) {
            asm volatile("st.global.v2.f32 [%0], {%1,%2};\n"
                         :: "l"(C + (size_t)gm * K + gn), "f"(c[f][0]), "f"(c[f][1]));
        } else if (gm < M && gn < K) {
            C[(size_t)gm * K + gn] = c[f][0];
            if (gn + 1 < K) C[(size_t)gm * K + gn + 1] = c[f][1];
        }
        int gm2 = gm + 8;
        if (v2_ok && gm2 < M && gn + 1 < K) {
            asm volatile("st.global.v2.f32 [%0], {%1,%2};\n"
                         :: "l"(C + (size_t)gm2 * K + gn), "f"(c[f][2]), "f"(c[f][3]));
        } else if (gm2 < M && gn < K) {
            C[(size_t)gm2 * K + gn] = c[f][2];
            if (gn + 1 < K) C[(size_t)gm2 * K + gn + 1] = c[f][3];
        }
    }
}

// fp32 FFMA consume variant (T52 alternative, user steer "if it makes sense
// to do 1 fma pass do so"): ONE FMA pass per dot on the CUDA cores instead
// of three tf32 tensor passes. Ceiling analysis (2026-12-01): GB10 FFMA
// peak ~39.4 TFLOPS measured (microbench) -> a 55%-of-peak kernel runs the
// perf shape in ~24 ms — cuBLAS parity; the 3xTF32 path's 3-pass tax caps
// it at ~13.3 TFLOPS (measured 30.9 ms). This kernel reuses the 3xTF32
// kernel's entire data movement (staging, 3-stage cp.async pipeline,
// XOR-swizzled A, padded B) and swaps the consume loop for a classic
// register-blocked FFMA: thread (tx,ty) owns an 8x8 output micro-tile
// (64 fp32 accumulators).
__global__ void __launch_bounds__(256)
mm_ffma_kernel(const float* __restrict__ A, const float* __restrict__ B,
               float* __restrict__ C, int M, int N, int K,
               int k_begin, int k_end, int atomic_out) {
    extern __shared__ float smem[];
    float* A_s = smem;                                   // [MM_STAGES][128][32] XOR-swizzled
    float* B_s = smem + MM_STAGES * MM_BM * MM_BK;       // [MM_STAGES][32][136]

    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;              // 16x16 threads
    const int row0 = blockIdx.y * MM_BM;
    const int col0 = blockIdx.x * MM_BN;
    const int trow = ty * 8, tcol = tx * 8;              // 8x8 micro-tile origin

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;

    const int nkblk = (k_end - k_begin + MM_BK - 1) / MM_BK;

    // staging: identical to the 3xTF32 kernels (16B cp.async vectors, XOR
    // swizzle on A, +8-padded B, scalar edge path in the same launch)
    auto stage_ab = [&](int stage, int k0) {
        float* dstA = A_s + stage * MM_BM * MM_BK;
        float* dstB = B_s + stage * MM_BK * MM_B_STRIDE;
        // Same 16B-alignment rule as mm_kernel/mm_kernel_sk1: odd N/K row
        // strides break cp.async alignment even in-bounds (511x509x513 fault).
        bool a_full = (row0 + MM_BM <= M) && ((k0 + MM_BK) <= k_end) && ((N & 3) == 0);
        bool b_full = (col0 + MM_BN <= K) && ((k0 + MM_BK) <= k_end) && ((K & 3) == 0);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int idx = tid + j * 256;
            {
                int m = idx >> 3, k4 = (idx & 7) * 4;
                int gm = row0 + m, gk = k0 + k4;
                unsigned daddr = (unsigned)__cvta_generic_to_shared(dstA + m * MM_BK + (k4 ^ ((m & 3) << 3)));
                if (a_full) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(A + (size_t)gm * N + gk));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int k = k4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(dstA + m * MM_BK + (k ^ ((m & 3) << 3)));
                        float v = (gm < M && k0 + k < k_end) ? A[(size_t)gm * N + k0 + k] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            }
            {
                int k = idx >> 5, n4 = (idx & 31) * 4;
                int gk = k0 + k, gn = col0 + n4;
                unsigned daddr = (unsigned)__cvta_generic_to_shared(dstB + k * MM_B_STRIDE + n4);
                if (b_full) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(B + (size_t)gk * K + gn));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int n = n4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(dstB + k * MM_B_STRIDE + n);
                        float v = (gn + q < K && gk < k_end) ? B[(size_t)gk * K + gn + q] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    #pragma unroll
    for (int s = 0; s < MM_STAGES - 1; s++) {
        if (s < nkblk) stage_ab(s, k_begin + s * MM_BK);
        else asm volatile("cp.async.commit_group;\n");
    }

    for (int kb = 0; kb < nkblk; kb++) {
        int stage = kb % MM_STAGES;
        const float* sA = A_s + stage * MM_BM * MM_BK;
        const float* sB = B_s + stage * MM_BK * MM_B_STRIDE;
        asm volatile("cp.async.wait_group %0;\n" :: "n"(MM_STAGES - 2));
        __syncthreads();

        int next_kb = kb + MM_STAGES - 1;
        if (next_kb < nkblk) stage_ab(next_kb % MM_STAGES, k_begin + next_kb * MM_BK);

        // FFMA consume: 8 A registers (this thread's rows), 8 B registers
        // (its columns), 64 FMA per k-step — 2048 FMA per thread per
        // BK=32 block. The A read un-swizzles per row; the B read is
        // conflict-free (n-fast, tx spreads banks).
        #pragma unroll
        for (int kk = 0; kk < MM_BK; kk++) {
            float ar[8], br[8];
            #pragma unroll
            for (int i = 0; i < 8; i++)
                ar[i] = sA[(trow + i) * MM_BK + (kk ^ (((trow + i) & 3) << 3))];
            // B row as 2x LDS.128 (tcol*4B = tx*32B — 16B-aligned): halves
            // the B-read instruction count
            {
                const float* brow = sB + kk * MM_B_STRIDE + tcol;
                unsigned b0 = (unsigned)__cvta_generic_to_shared(brow);
                unsigned b1 = (unsigned)__cvta_generic_to_shared(brow + 4);
                asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                             : "=f"(br[0]), "=f"(br[1]), "=f"(br[2]), "=f"(br[3]) : "r"(b0));
                asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                             : "=f"(br[4]), "=f"(br[5]), "=f"(br[6]), "=f"(br[7]) : "r"(b1));
            }
            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }

    // epilogue: same pairing rule as the tensor kernels — the vectorized v2
    // store covers (gn, gn+1) pairs when K is even; the scalar path keeps
    // both columns (the zero-column rule: EVERY branch stores both).
    const bool v2_ok = ((K & 1) == 0);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int gm = row0 + trow + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            int gn = col0 + tcol + j;
            if (gn >= K) break;
            if (gn + 1 < K) {
                if (atomic_out) {
                    atomicAdd(&C[(size_t)gm * K + gn], acc[i][j]);
                    atomicAdd(&C[(size_t)gm * K + gn + 1], acc[i][j + 1]);
                } else if (v2_ok) {
                    asm volatile("st.global.v2.f32 [%0], {%1,%2};\n"
                                 :: "l"(C + (size_t)gm * K + gn), "f"(acc[i][j]), "f"(acc[i][j + 1]));
                } else {
                    C[(size_t)gm * K + gn] = acc[i][j];
                    C[(size_t)gm * K + gn + 1] = acc[i][j + 1];
                }
            } else {
                // last odd column
                if (atomic_out) atomicAdd(&C[(size_t)gm * K + gn], acc[i][j]);
                else C[(size_t)gm * K + gn] = acc[i][j];
            }
        }
    }
}

static bool smem_configured = false;

// =====================================================================================
// T55 per-shape picker: cuBLAS keeps an ensemble of kernels and picks per
// shape; so do we. Two paths:
//   - tiles < 96 AND enough inner work: SPLIT-K (T53) — the tile grid
//     underfills 48 SMs, so partition the inner dim into sk BK-granular
//     ranges, one atomicAdd-partial kernel per range, C pre-zeroed per call.
//     sk is chosen to reach ~4 waves of 48 SMs.
//   - otherwise: whole-K kernel (the perf shape lands here: 2048 tiles =
//     42 waves — no quantization to fix).
// Picker thresholds are compile-time constants tuned on the GB10; runtime
// branching on shape only (never __CUDA_ARCH__).
// =====================================================================================
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    size_t smem_bytes = (size_t)MM_STAGES * (MM_BM * MM_BK + MM_BK * MM_B_STRIDE) * sizeof(float);
    if (!smem_configured) {
        // 99 KB exceeds the 48 KB default — opt in once per process.
        // (GB10's sharedMemPerBlockOptin is 99.0 KB; the pipeline is sized
        // to land exactly on it.)
        cudaFuncSetAttribute(mm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        cudaFuncSetAttribute(mm_kernel_sk1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        cudaFuncSetAttribute(mm_ffma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        smem_configured = true;
    }
    int tiles = ((K + MM_BN - 1) / MM_BN) * ((M + MM_BM - 1) / MM_BM);
    long long inner_iters = (long long)M * K * N;   // rough work scale
    // split-K when the tile grid underfills (few waves) and there is work
    // spread worth the atomic+zeroing overhead
    if (tiles < 96 && inner_iters >= (1LL << 28)) {
        // choose SK to reach ~4+ waves of 48 SMs
        int sk = 1;
        while (tiles * sk < 192 && sk < 8) sk++;
        if (sk > 1) {
            // k boundaries at BK granularity: 16B cp.async needs 16B-aligned
            // global addresses (k offset multiple of 4 floats — BK granularity
            // guarantees it; measured: a non-BK-aligned boundary crashed with
            // a misaligned-address fault)
            int kper = ((N + sk - 1) / sk + MM_BK - 1) / MM_BK * MM_BK;
            // ROUND-27: single-launch split-K. grid.z = sk, each z-slice derives
            // its OWN k-range from blockIdx.z (k_begin < 0 sentinel), so the sk
            // reduction ranges run CONCURRENTLY (tiles*sk blocks) instead of as
            // sk sequential underfilled launches. The old sequential form left
            // the GPU 2/3 idle on these 0.33-wave shapes and paid sk launch
            // latencies. (The earlier "grid.z makes sk copies atomicAdd" warning
            // was a different bug — every z-slice computing the FULL range; here
            // each slice computes a distinct range, which is correct split-K.)
            cudaMemsetAsync(C, 0, (size_t)M * K * sizeof(float), 0);
            dim3 grid((K + MM_BN - 1) / MM_BN, (M + MM_BM - 1) / MM_BM, sk);
            mm_kernel<<<grid, 256, smem_bytes>>>(A, B, C, M, N, K, -1, 0, nullptr, kper);
            cudaDeviceSynchronize();
            return;
        }
    }
    dim3 grid((K + MM_BN - 1) / MM_BN, (M + MM_BM - 1) / MM_BM);
    // T55 picker, second axis: fp32-FFMA vs 3xTF32 — BOTH paths kept.
    // Measured at the perf shape (2026-12-01): FFMA 28.6 ms / 14.41 TFLOPS
    // (corner 4.0e-6, fp32-exact accumulate) vs 3xTF32 31.6 ms / 13.04
    // (corner 2.9e-5) — the single FMA pass wins AND has 100x the accuracy
    // margin, so it is the DEFAULT. MM_TF32=1 forces the tensor path (kept
    // for shapes where its register footprint or instruction mix wins, and
    // as the fallback if a future tolerance tightening re-favors it).
    static int ffma_mode = -1;
    if (ffma_mode < 0) {
        const char* e = getenv("MM_TF32");
        ffma_mode = (e && atoi(e)) ? 0 : 1;
    }
    if (ffma_mode) {
        mm_ffma_kernel<<<grid, 256, smem_bytes>>>(A, B, C, M, N, K, 0, N, 0);
    } else {
        mm_kernel_sk1<<<grid, 256, smem_bytes>>>(A, B, C, M, N, K);
    }
    cudaDeviceSynchronize();
}
