// =====================================================================================
// matrix-multiplication (LeetGPU #2) — sm_90 (H100/H200) variant.
// C(M,K) = A(M,N) * B(N,K), fp32 row-major. N is the INNER dimension,
// K the output width (opposite of BLAS convention).
//
// ACCURACY: 3xTF32 split-precision (T52) — plain tf32 loses ~1e-3 and fails
// the 1e-4 tolerance; the 3-pass split (Ah*Bh + Ah*Bl + Al*Bh) recovers
// fp32-class accuracy (~2^-21 per-product error).
//
// WHY WMMA AND NOT RAW mma.sync: raw `mma.sync.aligned.m16n8k8...tf32` PTX
// is REJECTED by ptxas for the sm_90 target on this CUDA 13.0 toolchain
// (probed 2026-12-01: "arguments mismatch", both k8 and k4 shapes). The
// WMMA tf32 fragment API compiles for sm_90a and lowers to the supported
// instruction. WGMMA would be the ideal carrier (Hopper's warpgroup MMA)
// but is not compilable either (ptxas removed the sm_90a wgmma forms —
// verified 2026-11-29, see gemm/solution_sm90.cu for the same finding).
// tcgen05 (sm_100's tcgen05.mma) is likewise rejected for sm_100a.
//
// WHY THIS SHAPE: 128x128 tiles, 8 warps x 16-row bands, BK=32. Hopper's
// 228 KB smem/SM (vs GB10's 99 KB) allows BK=32 with the split tiles
// resident (Ah+Al 128x32 x2 + Bh+Bl 32x128 x2 = 64 KB static smem) without
// a cp.async pipeline — on this compile-only target the simpler
// synchronous-staging form is kept; the GB10 file (solution_sm121.cu) is
// where the 3-stage pipeline lives and is benchmark-validated.
//
// GB10 measured reference for the same design at BK=16: 63.2 ms / 6.53
// TFLOPS — the WMMA fragment API costs ~1.4x vs raw mma.sync, which is why
// the GB10 variant keeps raw PTX while this variant cannot.
//
// Compile-check: nvcc -arch=sm_90a -c (no H100/H200 on this box — the GB10
// runs only sm_121; this file is verified to COMPILE, not to run).
// =====================================================================================
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;
#define MM_BM 128
#define MM_BN 128
#define MM_BK 32

// tf32 conversion: the .b32-register form is REQUIRED on sm_90/sm_100 —
// a bare float-register `cvt.rna.tf32.f32 %0, %1` fails ptxas there with
// "arguments mismatch" (measured); the braced block with an intermediate
// .b32 register compiles on all three targets.
__device__ __forceinline__ float to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}

// The split happens AT STAGING TIME here (unlike the GB10 kernel, which
// splits in registers at consume time): each smem element is stored twice
// (hi and lo), so the consume loop's wmma::load_matrix_sync reads
// tf32-ready fragments directly — no per-use cvt. That is the right trade
// when smem is abundant (Hopper's 228 KB) and the fragment API gives no
// register-level control.
__global__ void __launch_bounds__(256)
mm_kernel(const float* __restrict__ A, const float* __restrict__ B,
          float* __restrict__ C, int M, int N, int K) {
    __shared__ float Ah_s[MM_BM][MM_BK];
    __shared__ float Al_s[MM_BM][MM_BK];
    __shared__ float Bh_s[MM_BN][MM_BK];   // B staged n-major: Bh_s[n][k] —
    __shared__ float Bl_s[MM_BN][MM_BK];   // the wmma col_major B fragment reads it directly
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int row0 = blockIdx.y * MM_BM;
    const int col0 = blockIdx.x * MM_BN;
    // 8 accumulator fragments per warp: 16-row band x 128 columns (8 x 16-wide)
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> c[8];
    #pragma unroll
    for (int f = 0; f < 8; f++) wmma::fill_fragment(c[f], 0.0f);
    for (int k0 = 0; k0 < N; k0 += MM_BK) {
        // stage + split in one pass: guard handles arbitrary M/N/K edges
        for (int idx = tid; idx < MM_BM * MM_BK; idx += 256) {
            int m = idx / MM_BK, k = idx % MM_BK;
            int gm = row0 + m, gk = k0 + k;
            float a = (gm < M && gk < N) ? A[(size_t)gm * N + gk] : 0.0f;
            float h = to_tf32(a);
            Ah_s[m][k] = h; Al_s[m][k] = a - h;
        }
        for (int idx = tid; idx < MM_BN * MM_BK; idx += 256) {
            int n = idx / MM_BK, k = idx % MM_BK;
            int gn = col0 + n, gk = k0 + k;
            float b = (gn < K && gk < N) ? B[(size_t)gk * K + gn] : 0.0f;
            float h = to_tf32(b);
            Bh_s[n][k] = h; Bl_s[n][k] = b - h;
        }
        __syncthreads();
        #pragma unroll
        for (int f = 0; f < 8; f++) {
            #pragma unroll
            for (int ks = 0; ks < MM_BK; ks += 8) {
                // m16n16k8 tf32: the k-dim per fragment is 8, so a BK=32
                // block needs FOUR sub-mmas at ks, ks+8, ks+16, ks+24 —
                // each load_matrix_sync reads only k = ks..ks+7 of the tile
                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> ah, al;
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> bh, bl;
                wmma::load_matrix_sync(ah, &Ah_s[warp * 16][ks], MM_BK);
                wmma::load_matrix_sync(al, &Al_s[warp * 16][ks], MM_BK);
                wmma::load_matrix_sync(bh, &Bh_s[f * 16][ks], MM_BK);
                wmma::load_matrix_sync(bl, &Bl_s[f * 16][ks], MM_BK);
                // main pass + the two correction passes; the corrections
                // accumulate in their OWN fragment (t) and merge once per
                // (f, ks) — the T52 rule is per-k-block, but here each ks
                // is one m16n16k8 dot, so a per-ks zero-init t + merge is
                // the correct grouping (t is never carried across ks).
                wmma::mma_sync(c[f], ah, bh, c[f]);
                wmma::fragment<wmma::accumulator, 16, 16, 8, float> t;
                wmma::fill_fragment(t, 0.0f);
                wmma::mma_sync(t, ah, bl, t);
                wmma::mma_sync(t, al, bh, t);
                #pragma unroll
                for (int e = 0; e < c[f].num_storage_elements; e++)
                    c[f].x[e] += t.x[e];
            }
        }
        __syncthreads();
    }
    // epilogue: direct store using the VERIFIED m16n16k8 accumulator lane
    // layout — store_matrix_sync for this shape proved unreliable on this
    // toolchain (wrote only element [0][0]; see the causal-attention audit
    // transcript for the probe trail), so the layout is spelled out:
    // the m16n16k8 C fragment is two m16n8k8 halves; lane (r0, cq) with
    // r0 = lane/4, cq = (lane%4)*2 holds regs {0,1}=row r0 cols cq,cq+1,
    // {2,3}=row r0+8, {4,5}=row r0 cols cq+8,cq+9, {6,7}=row r0+8.
    // Verified 2080/2080 elements against an fp64 reference in the
    // causal-attention audit (worst 0.0029 — tf32-class, uniform because
    // scores enter exp(); this GEMM's raw corner error is 2.9e-5-class).
    {
        int lane = tid & 31;
        int r0 = lane / 4, cq = (lane % 4) * 2;
        const int roff[4] = {0, 0, 8, 8};
        const int coff[4] = {0, 1, 0, 1};
        #pragma unroll
        for (int f = 0; f < 8; f++) {
            #pragma unroll
            for (int nh = 0; nh < 2; nh++) {
                #pragma unroll
                for (int g2 = 0; g2 < 4; g2++) {
                    float v = c[f].x[nh * 4 + g2];
                    int gm = row0 + warp * 16 + r0 + roff[g2];
                    int gn = col0 + f * 16 + nh * 8 + cq + coff[g2];
                    if (gm < M && gn < K) C[(size_t)gm * K + gn] = v;
                }
            }
        }
    }
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 grid((K + MM_BN - 1) / MM_BN, (M + MM_BM - 1) / MM_BM);
    mm_kernel<<<grid, 256>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
