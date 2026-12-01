// sm90 variant (H100/H200): 3xTF32 split-precision
// tensor-core GEMM via the WMMA tf32 API (mma.sync m16n8k8 raw PTX is
// rejected by ptxas for the sm_90 target on this CUDA 13.0 toolchain —
// verified 2026-12-01; the WMMA tf32 fragment path compiles on both and
// lowers to the supported instruction). WGMMA/tcgen05 are not compilable
// on this toolchain (verified 2026-11-29 / 2026-12-01).
// Plain tf32 breaks the 1e-4 tolerance; the 3-pass split (Ah·Bh + Ah·Bl +
// Al·Bh) restores ~fp32 accuracy. 128x128 tiles, 8 warps x 16-row bands,
// BK=32 (228/227 KB smem/SM on Hopper/Blackwell vs 99 KB on GB10).
// NOTE the problem's naming: N is the INNER dimension, K the output width.
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;
#define MM_BM 128
#define MM_BN 128
#define MM_BK 32
__device__ __forceinline__ float to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__global__ void __launch_bounds__(256)
mm_kernel(const float* __restrict__ A, const float* __restrict__ B,
          float* __restrict__ C, int M, int N, int K) {
    __shared__ float Ah_s[MM_BM][MM_BK];
    __shared__ float Al_s[MM_BM][MM_BK];
    __shared__ float Bh_s[MM_BN][MM_BK];
    __shared__ float Bl_s[MM_BN][MM_BK];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int row0 = blockIdx.y * MM_BM;
    const int col0 = blockIdx.x * MM_BN;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> c[8];
    #pragma unroll
    for (int f = 0; f < 8; f++) wmma::fill_fragment(c[f], 0.0f);
    for (int k0 = 0; k0 < N; k0 += MM_BK) {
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
                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> ah, al;
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> bh, bl;
                wmma::load_matrix_sync(ah, &Ah_s[warp * 16][ks], MM_BK);
                wmma::load_matrix_sync(al, &Al_s[warp * 16][ks], MM_BK);
                wmma::load_matrix_sync(bh, &Bh_s[f * 16][ks], MM_BK);
                wmma::load_matrix_sync(bl, &Bl_s[f * 16][ks], MM_BK);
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
