// =====================================================================================
// lora-linear (LeetGPU #85, medium) — GB10 (sm_121) variant.
//
// ROUND-21 TENSOR PATH — 3xTF32 mma.sync m16n8k8 for the base GEMM
// (output = x·Wᵀ), the dense part that dominates runtime (8.6 of the 8.9
// GFLOP at the perf shape; the two LoRA passes are 0.03 GFLOP and
// rank-64 shaped — mma-inexpressible, they keep the exact CUDA-core
// regblock kernel). The shipped fp32 regblock ran the perf shape at
// ~4.6 TFLOPS; the dense tensor machinery (matrix-multiplication /
// muon-optimizer / fused-layernorm-linear-gelu) reaches 11-13 TF on
// this box.
//
// TOLERANCE GATE (probed FIRST, /tmp/lora21/probe_tol.cpp, harness
// distributions x ~ U[-1,1], W ~ U[-0.1,0.1], double reference, spec bar
// 1e-3 + 1e-3·|ref| (harness compare_f), K=N=4096, 600 sampled cells
// x 5 seeds):
//   plain tf32: 3-8/600 cells BAD, worst err/bar 1.29-1.85 — OUT (the
//     11-bit mantissa truncation; at |ref|~25 the bar is only ~2.5e-2
//     while tf32 product noise sums to ~4e-2).
//   3xTF32 (hi = tf32(x), lo = x - hi; C = Ah*Bh + Ah*Bl + Al*Bh,
//     corrections merged once per k-block): 0 bad cells at every seed,
//     worst err/bar 0.0012-0.0018 — the same class as the fp32-seq
//     accumulation noise itself (which measures 0.0038-0.0055). The
//     dropped Al*Bl term is a fixed 2^-22-relative floor that CANNOT sum
//     constructively over K (lo magnitudes are ~2^-11 of the operands).
//   fp32-seq control: 0 bad, worst 0.0038-0.0055 — the bar is
//     calibrated to fp32-accumulation reassociation, not exactness.
//
// STRUCTURE (the muon-optimizer / multi-lora-batched-linear pattern
// verbatim): 128x128 output tile, 256 threads (8 warps, one 16-row band
// each, 16 m16n8 column fragments per warp), BK=32 k-block, 2-stage
// cp.async pipeline (66 KB — 3 stages would need 99 KB = the GB10 optin
// cap), A XOR-swizzled in-row, B tile +8-padded (stride 136: fragment
// banks all 32 distinct, 544 = 34*16 keeps cp.async vectors aligned),
// Hilbert tile rasterization (host d2xy order cached per shape — W is
// 64 MB vs the 24 MB L2; strip order re-reads the N axis 32x).
// Zero-padded scalar edge strips in the same launch: partial tiles are
// exact, so the gate is a pure size threshold.
//
// Bᵀ ACCESS: the base GEMM needs Wᵀ (W is (d_out, d_in) row-major) —
// Bᵀ[k][n] = W[n][k] is an index flip, not a transpose copy: the B-side
// stages W rows as "columns" by loading 4 consecutive k per (n, k4) and
// transposing into the k-major smem tile (4 scalar smem stores per
// float4 load), the same form as the shipped regblock kernel's B side.
//
// DISPATCH: tensor base GEMM when batch >= 128 && d_out >= 128 &&
// d_in >= 32 (the perf shape and every large request; partial tiles
// exact via zero-padded edge staging — size gate, not alignment).
// Everything else — the whole harness edge suite (1x4x4x1, 2x8x8x2,
// 4x16x16x1, 16x64x64x8, 32x128x64x16) — takes the exact fp32
// CUDA-core path in solution_common.cuh (lora_cuda_core_solve).
// The two LoRA GEMMs always take the CUDA-core path: kernel 2
// (batch x rank, N=rank=64 < 128) and kernel 3 (K=rank=64 < 128, and
// its alpha/beta epilogue accumulates into output — the tensor kernel
// writes C only).
// sm_90/sm_100 keep the CUDA-core path entirely (mma.sync tf32 PTX is
// ptxas-rejected on sm_90; no H100/B200 on this box).
// =====================================================================================
#include "solution_common.cuh"

#include <vector>

#define LL21_BM 128
#define LL21_BN 128
#define LL21_BK 32
#define LL21_STAGES 2
// B tile [k][n], n fastest; the +8 pad spreads the fragment-load bank
// pattern (stride 136: banks (8k + 8f + g) % 32, all 32 distinct) while
// keeping every 16B staging vector aligned (544 = 34*16).
#define LL21_B_STRIDE (LL21_BN + 8)

__device__ __forceinline__ float ll21_to_tf32(float x) {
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
__device__ __forceinline__ void ll21_mma_tf32(float* d, const float* a, const float* b,
                                              const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// C = A·Bᵀ over a 128x128 output tile (A is (M,K) row-major, B is (N,K)
// row-major so Bᵀ[k][n] = B[n][k]); zero-padded edge staging keeps
// partial tiles exact (out-of-range rows/cols stage as 0 and compute
// garbage-free zeros the epilogue never stores).
__global__ void __launch_bounds__(256)
ll21_tensor_kernel(const float* __restrict__ A, const float* __restrict__ B,
                   float* __restrict__ C, int M, int N, int K,
                   const int* __restrict__ tile_order) {
    extern __shared__ float smem[];
    float* A_s = smem;                                   // [LL21_STAGES][128][32] XOR-swizzled cols
    float* B_s = smem + LL21_STAGES * LL21_BM * LL21_BK; // [LL21_STAGES][32][136]

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    // Hilbert rasterization: concurrent CTAs stay 2D-local, so a wave's
    // operand slices stay L2-resident (strip order re-reads one axis).
    const int linear = tile_order[blockIdx.x + blockIdx.y * gridDim.x];
    const int row0 = (linear / gridDim.x) * LL21_BM;
    const int col0 = (linear % gridDim.x) * LL21_BN;
    const int g = lane >> 2, t = lane & 3;

    // 16 accumulator fragments per warp = 16 columns x 16 rows = the warp's
    // 16x128 output band. 64 registers of accumulator state.
    float c[16][4];
    #pragma unroll
    for (int f = 0; f < 16; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) c[f][e] = 0.0f;

    const int nkblk = (K + LL21_BK - 1) / LL21_BK;

    auto stage_ab = [&](int stage, int k0) {
        float* dstA = A_s + stage * LL21_BM * LL21_BK;
        float* dstB = B_s + stage * LL21_BK * LL21_B_STRIDE;
        bool a_full = (row0 + LL21_BM <= M) && ((k0 + LL21_BK) <= K) && ((K & 3) == 0);
        bool b_full = (col0 + LL21_BN <= N) && ((k0 + LL21_BK) <= K) && ((K & 3) == 0);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int idx = tid + j * 256;
            {   // A[m][k]: vector of 4 consecutive k along the x row
                int m = idx >> 3, k4 = (idx & 7) * 4;
                int gm = row0 + m, gk = k0 + k4;
                unsigned daddr = (unsigned)__cvta_generic_to_shared(
                    dstA + m * LL21_BK + (k4 ^ ((m & 3) << 3)));
                if (a_full) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(daddr), "l"(A + (size_t)gm * K + gk));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int k = k4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(
                            dstA + m * LL21_BK + (k ^ ((m & 3) << 3)));
                        float v = (gm < M && k0 + k < K) ? A[(size_t)gm * K + k0 + k] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            }
            {   // Bt[k][n] with B[n][k]: one float4 per (n, k4) — 4
                // consecutive k of ONE W row — transposed into the
                // k-major smem tile (4 scalar smem stores).
                int n = idx >> 3, k4 = (idx & 7) * 4;
                int gn = col0 + n, gk = k0 + k4;
                if (b_full) {
                    const float4* b4 = (const float4*)B;
                    float4 vb = b4[(size_t)gn * (K / 4) + (gk / 4)];
                    asm volatile("st.shared.f32 [%0], %1;\n"
                                 :: "r"((unsigned)__cvta_generic_to_shared(
                                        dstB + (k4 + 0) * LL21_B_STRIDE + n)), "f"(vb.x));
                    asm volatile("st.shared.f32 [%0], %1;\n"
                                 :: "r"((unsigned)__cvta_generic_to_shared(
                                        dstB + (k4 + 1) * LL21_B_STRIDE + n)), "f"(vb.y));
                    asm volatile("st.shared.f32 [%0], %1;\n"
                                 :: "r"((unsigned)__cvta_generic_to_shared(
                                        dstB + (k4 + 2) * LL21_B_STRIDE + n)), "f"(vb.z));
                    asm volatile("st.shared.f32 [%0], %1;\n"
                                 :: "r"((unsigned)__cvta_generic_to_shared(
                                        dstB + (k4 + 3) * LL21_B_STRIDE + n)), "f"(vb.w));
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int k = k4 + q;
                        unsigned d1 = (unsigned)__cvta_generic_to_shared(
                            dstB + k * LL21_B_STRIDE + n);
                        float v = (gn < N && k0 + k < K) ? B[(size_t)gn * K + k0 + k] : 0.f;
                        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(d1), "f"(v));
                    }
                }
            }
        }
        // one commit per stage — the wait counts groups (empty paths too)
        asm volatile("cp.async.commit_group;\n");
    };

    #pragma unroll
    for (int s = 0; s < LL21_STAGES - 1; s++) {
        if (s < nkblk) stage_ab(s, s * LL21_BK);
        else asm volatile("cp.async.commit_group;\n");
    }

    for (int kb = 0; kb < nkblk; kb++) {
        int stage = kb % LL21_STAGES;
        const float* sA = A_s + stage * LL21_BM * LL21_BK;
        const float* sB = B_s + stage * LL21_BK * LL21_B_STRIDE;
        asm volatile("cp.async.wait_group %0;\n" :: "n"(LL21_STAGES - 2));
        __syncthreads();

        int next_kb = kb + LL21_STAGES - 1;
        if (next_kb < nkblk) stage_ab(next_kb % LL21_STAGES, next_kb * LL21_BK);

        // A fragments are f-INDEPENDENT: load the 4 k8-chunks once per
        // k-block, reuse across all 16 column fragments.
        const int m0 = warp * 16 + g;
        float A_all[4][4];
        {
            #pragma unroll
            for (int ks = 0; ks < LL21_BK; ks += 8) {
                // un-swizzle: physical column = logical k ^ ((row&3)<<3)
                int sw0 = (m0 & 3) << 3, sw8 = ((m0 + 8) & 3) << 3;
                A_all[ks >> 3][0] = sA[m0 * LL21_BK + (ks + t) ^ sw0];
                A_all[ks >> 3][1] = sA[(m0 + 8) * LL21_BK + (ks + t) ^ sw8];
                A_all[ks >> 3][2] = sA[m0 * LL21_BK + (ks + t + 4) ^ sw0];
                A_all[ks >> 3][3] = sA[(m0 + 8) * LL21_BK + (ks + t + 4) ^ sw8];
            }
        }
        #pragma unroll
        for (int f = 0; f < 16; f++) {
            // correction accumulators merge ONCE per k-block (the T52 trap)
            float t1[4] = {0,0,0,0}, t2[4] = {0,0,0,0};
            int n0 = f * 8 + g;
            #pragma unroll
            for (int ks = 0; ks < LL21_BK; ks += 8) {
                float braw[2];
                const float* araw = A_all[ks >> 3];
                braw[0] = sB[(ks + t) * LL21_B_STRIDE + n0];
                braw[1] = sB[(ks + t + 4) * LL21_B_STRIDE + n0];
                // tf32 hi/lo split in registers: hi = tf32(x) (11-bit
                // mantissa), lo = x - hi captures the next ~13 bits.
                float ah[4], al[4], bh[2], bl[2];
                #pragma unroll
                for (int e = 0; e < 4; e++) { ah[e] = ll21_to_tf32(araw[e]); al[e] = araw[e] - ah[e]; }
                #pragma unroll
                for (int e = 0; e < 2; e++) { bh[e] = ll21_to_tf32(braw[e]); bl[e] = braw[e] - bh[e]; }
                ll21_mma_tf32(c[f], ah, bh, c[f]);   // Ah*Bh  (main product)
                ll21_mma_tf32(t1, ah, bl, t1);       // Ah*Bl  (correction 1)
                ll21_mma_tf32(t2, al, bh, t2);       // Al*Bh  (correction 2)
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
static void ll21_hilbert_d2xy(int s, unsigned d, int* xp, int* yp) {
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
static int ll21_gx = 0, ll21_gy = 0;
static int* ll21_order = nullptr;
static size_t ll21_order_cap = 0;
static void ll21_ensure_hilbert_order(int gx, int gy) {
    if (gx == ll21_gx && gy == ll21_gy && ll21_order) return;
    int side = 1, s = 0;
    while (side < gx || side < gy) { side <<= 1; s++; }
    size_t need = (size_t)gx * gy;
    if (need > ll21_order_cap) {
        if (ll21_order) cudaFree(ll21_order);
        ll21_order_cap = need + need / 2;
        cudaMalloc(&ll21_order, ll21_order_cap * 4);
    }
    std::vector<int> h_order;
    h_order.reserve(need);
    for (unsigned d = 0; d < (unsigned)side * side && (int)h_order.size() < (int)need; d++) {
        int x, y;
        ll21_hilbert_d2xy(s, d, &x, &y);
        if (x < gx && y < gy) h_order.push_back(y * gx + x);
    }
    cudaMemcpy(ll21_order, h_order.data(), need * 4, cudaMemcpyHostToDevice);
    ll21_gx = gx; ll21_gy = gy;
}

static bool ll21_smem_configured = false;

// sm_121 dispatch: 3xTF32 tensor base GEMM (x·Wᵀ) for the large-shape
// gate; the exact fp32 CUDA-core path (lora_cuda_core_solve) for
// everything else. The two LoRA GEMMs ALWAYS run the CUDA-core path via
// lora_cuda_core_solve — kernel 2 is N=rank-shaped (< 128) and kernel 3
// needs the alpha/beta accumulate epilogue — so the tensor path here only
// replaces kernel 1 (the base GEMM fully writes output first either way,
// which is what makes kernel 3's read-modify-write safe).
extern "C" void solve(const float* x, const float* W, const float* A, const float* B,
                      float* output, int batch, int d_in, int d_out, int rank,
                      float lora_scale) {
    if (batch >= LL21_BM && d_out >= LL21_BN && d_in >= LL21_BK) {
        size_t smem_bytes = (size_t)LL21_STAGES *
                            (LL21_BM * LL21_BK + LL21_BK * LL21_B_STRIDE) * sizeof(float);
        if (!ll21_smem_configured) {
            cudaFuncSetAttribute(ll21_tensor_kernel,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int)smem_bytes);
            ll21_smem_configured = true;
        }
        dim3 grid((d_out + LL21_BN - 1) / LL21_BN, (batch + LL21_BM - 1) / LL21_BM);
        ll21_ensure_hilbert_order(grid.x, grid.y);
        ll21_tensor_kernel<<<grid, 256, smem_bytes>>>(x, W, output, batch, d_out, d_in,
                                                     ll21_order);
        cudaDeviceSynchronize();
        // LoRA passes only (base already done): hidden = x·Aᵀ, then
        // output += lora_scale·hidden·Bᵀ — the CUDA-core kernels 2+3.
        lora_cuda_core_solve(x, nullptr, A, B, output, batch, d_in, d_out, rank,
                            lora_scale);
    } else {
        lora_cuda_core_solve(x, W, A, B, output, batch, d_in, d_out, rank, lora_scale);
    }
}
