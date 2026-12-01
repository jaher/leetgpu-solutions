// 3xTF32 GEMM via mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
// 128x128 tile, 8 warps, BK=32 k-block, cp.async 3-stage pipeline.
// Shared layout: A tile [m][k] row-major stride 32; B tile [k][n] row-major
// stride 136 (padded +8 to kill the 4-way fragment-load bank conflict).
// Both tiles staged with cp.async.ca 4B (16 elements/thread/tile) so arbitrary
// M/N/K alignments work; tf32 hi/lo split in registers at consume time.
#include <cuda_runtime.h>

#define MM_BM 128
#define MM_BN 128
#define MM_BK 32
#define MM_STAGES 3
#define MM_B_STRIDE (MM_BN + 8)     // 136: pad kills bank conflicts on B frags

__device__ __forceinline__ float to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_tf32(float* d, const float* a, const float* b, const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__global__ void __launch_bounds__(256)
mm_kernel(const float* __restrict__ A, const float* __restrict__ B,
          float* __restrict__ C, int M, int N, int K,
          int k_begin, int k_end, float* /*unused*/, int) {
    extern __shared__ float smem[];
    float* A_s = smem;                                   // [MM_STAGES][128][32]
    float* B_s = smem + MM_STAGES * MM_BM * MM_BK;       // [MM_STAGES][32][136]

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

    const int nkblk = (k_end - k_begin + MM_BK - 1) / MM_BK;

    // --- staging ---------------------------------------------------------------
    // 4096 elements per tile, 256 threads x 16 elements.
    // A: element idx -> m = idx>>5, k = idx&31 (row-major, stride 32).
    // B: element idx -> k = idx>>7, n = idx&127 (row-major, stride 136).
    // Lanes within a warp write 32 consecutive elements of one row -> 32 banks,
    // conflict-free for both layouts.
    auto stage_ab = [&](int stage, int k0) {
        // 16B cp.async vectors: A[m][k0+4j..+3] (k-fast rows), B[k0+k][n0+4j..+3]
        // (n-fast) — 4x fewer copy instructions than the 4B form. Guards:
        // full-16B tiles take the vector path; boundary tiles take a scalar
        // edge path inside the same launch (T59 edge-strip principle).
        float* dstA = A_s + stage * MM_BM * MM_BK;
        float* dstB = B_s + stage * MM_BK * MM_B_STRIDE;
        const int vecs = 4;   // 16 elements per thread per tile (4096/256)
        bool a_full = (row0 + MM_BM <= M) && ((k0 + MM_BK) <= k_end);
        bool b_full = (col0 + MM_BN <= K) && ((k0 + MM_BK) <= k_end);
        #pragma unroll
        for (int j = 0; j < vecs; j++) {
            int idx = tid + j * 256;          // element index within the tile
            {   // A[m][k] vector of 4 consecutive k
                int m = idx >> 3, k4 = (idx & 7) * 4;   // 8 vec4 per 32-wide row
                int gm = row0 + m, gk = k0 + k4;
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

        // --- consume: 4 k8-chunks; fragments from smem --------------------------
        const int m0 = warp * 16 + g;
        // A fragments are f-INDEPENDENT: load all 4 ks-chunks once per
        // k-block and reuse across the 16 column fragments (4x fewer A
        // loads per k-block)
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
                // tf32 split in registers
                float ah[4], al[4], bh[2], bl[2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = to_tf32(araw[e]); al[e] = araw[e] - ah[e]; }
                #pragma unroll
                for (int e = 0; e < 2; e++) { bh[e] = to_tf32(braw[e]); bl[e] = braw[e] - bh[e]; }
                mma_tf32(c[f], ah, bh, c[f]);       // Ah*Bh
                mma_tf32(t1, ah, bl, t1);           // Ah*Bl
                mma_tf32(t2, al, bh, t2);           // Al*Bh
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) c[f][e] += t1[e] + t2[e];
        }
        __syncthreads();
    }

    // --- epilogue: atomicAdd partials (split-K safe; C pre-zeroed by caller)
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

// single-K variant with direct vectorized stores (no atomics): the
// whole-K-per-block path keeps its fast epilogue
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

    auto stage_ab = [&](int stage, int k0) {
        float* dstA = A_s + stage * MM_BM * MM_BK;
        float* dstB = B_s + stage * MM_BK * MM_B_STRIDE;
        bool a_full = (row0 + MM_BM <= M) && ((k0 + MM_BK) <= N);
        bool b_full = (col0 + MM_BN <= K) && ((k0 + MM_BK) <= N);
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

    // direct vectorized epilogue (whole-K path, no atomics)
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

static bool smem_configured = false;

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    size_t smem_bytes = (size_t)MM_STAGES * (MM_BM * MM_BK + MM_BK * MM_B_STRIDE) * sizeof(float);
    if (!smem_configured) {
        cudaFuncSetAttribute(mm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        cudaFuncSetAttribute(mm_kernel_sk1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        smem_configured = true;
    }
    int tiles = ((K + MM_BN - 1) / MM_BN) * ((M + MM_BM - 1) / MM_BM);
    long long inner_iters = (long long)M * K * N;   // rough work scale
    // split-K when the tile grid underfills (few waves) and there is work
    // to spread: tiles < 2*SMs and inner iters large enough to matter
    if (tiles < 96 && inner_iters >= (1LL << 28)) {
        // choose SK to reach ~4+ waves of 48 SMs
        int sk = 1;
        while (tiles * sk < 192 && sk < 8) sk++;
        if (sk > 1) {
            // k boundaries at BK granularity: 16B cp.async needs 16B-aligned
            // global addresses (k offset multiple of 4 floats — BK granularity
            // guarantees it)
            int kper = ((N + sk - 1) / sk + MM_BK - 1) / MM_BK * MM_BK;
            cudaMemsetAsync(C, 0, (size_t)M * K * sizeof(float), 0);
            dim3 grid((K + MM_BN - 1) / MM_BN, (M + MM_BM - 1) / MM_BM);  // grid.z must stay 1: each range launch covers all tiles
            for (int s = 0; s < sk; s++) {
                int kb = s * kper, ke = (s + 1) * kper;
                if (kb >= N) break;
                if (ke > N) ke = N;
                mm_kernel<<<grid, 256, smem_bytes>>>(A, B, C, M, N, K, kb, ke, nullptr, 0);
            }
            cudaDeviceSynchronize();
            return;
        }
    }
    dim3 grid((K + MM_BN - 1) / MM_BN, (M + MM_BM - 1) / MM_BM);
    mm_kernel_sk1<<<grid, 256, smem_bytes>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
