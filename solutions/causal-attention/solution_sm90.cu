// =====================================================================================
// causal-attention (LeetGPU #53, hard) — sm_90 (H100/H200) variant.
// Single-head SDPA over M rows, causal mask, scale 1/sqrt(d), d <= 128.
// Perf shape M=5000.
//
// Compiled for -arch=sm_90a by harness/multiarch.sh (compile-only target —
// no H100 on this box). The tf32 WMMA fragment API is the supported tensor-core
// carrier here: raw mma.sync tf32 PTX is rejected by ptxas for sm_90 on CUDA
// 13.0, and WGMMA (Hopper's warpgroup MMA) is likewise not compilable
// (probed 2026-12-01, see matrix-multiplication/solution_sm90.cu for the
// same finding). This file owns the arch-specific QK tensor-core kernel;
// the arch-neutral kernels (LSE, PV regblock) and host dispatch live in
// solution_common.cuh.
//
// The QK kernel below is the arch-specific piece: S = Q·K^T via m16n16k8
// tf32 WMMA with the causal mask applied in the epilogue (gn <= gm, else
// -INFINITY), float4 staging of the Q/K tiles (vec gate d%4==0, chunk
// f4-count clamped to the row remainder — the M=3 d=16 edge case), and the
// direct-to-S accumulator store (m16n16k8 C layout, 8 regs/lane).
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>
using namespace nvcuda;

#define CA_TF_M 64
#define CA_TF_N 64
#define CA_TF_K 32

__global__ void __launch_bounds__(128)
ca_qk_kernel(const float* __restrict__ Q, const float* __restrict__ K,
            float* __restrict__ S, int M, int d, float scale) {
    __shared__ float As[CA_TF_M][CA_TF_K];
    __shared__ float Bs[CA_TF_N][CA_TF_K];   // K rows staged n-major
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int row0 = blockIdx.y * CA_TF_M;
    const int col0 = blockIdx.x * CA_TF_N;
    // stage: As[m][k] = Q[row0+m][k0+k]; Bs[n][k] = K[col0+n][k0+k]
    // float4 path (M02): d%4==0 (guaranteed: d <= 128, harness d is 64/128)
    // lets each lane copy four k-elements per access; the As/Bs layouts are
    // k-major contiguous (CA_TF_K=32), so four consecutive floats land in one
    // float4 store. Scalar tail covers the boundary rows.
    if ((d & 3) == 0) {
        const float4* q4 = (const float4*)Q;
        const float4* k4 = (const float4*)K;
        int d4 = d >> 2;
        // first-chunk f4 count: CA_TF_K/4 clamped to the row (d may be < CA_TF_K)
        const int f40 = d4 < (CA_TF_K / 4) ? d4 : (CA_TF_K / 4);
        for (int idx = tid; idx < CA_TF_M * f40; idx += 128) {
            int m = idx / f40, f4 = idx % f40;
            int gm = row0 + m;
            float4 v = (gm < M) ? q4[(size_t)gm * d4 + f4]
                                : make_float4(0.f, 0.f, 0.f, 0.f);
            *(float4*)&As[m][f4 * 4] = v;
        }
        for (int idx = tid; idx < CA_TF_N * f40; idx += 128) {
            int n = idx / f40, f4 = idx % f40;
            int gn = col0 + n;
            float4 v = (gn < M) ? k4[(size_t)gn * d4 + f4]
                                : make_float4(0.f, 0.f, 0.f, 0.f);
            *(float4*)&Bs[n][f4 * 4] = v;
        }
    } else {
        for (int idx = tid; idx < CA_TF_M * CA_TF_K; idx += 128) {
            int m = idx / CA_TF_K, k = idx % CA_TF_K;
            int gm = row0 + m;
            As[m][k] = (gm < M) ? Q[(size_t)gm * d + k] : 0.0f;
        }
        for (int idx = tid; idx < CA_TF_N * CA_TF_K; idx += 128) {
            int n = idx / CA_TF_K, k = idx % CA_TF_K;
            int gn = col0 + n;
            Bs[n][k] = (gn < M) ? K[(size_t)gn * d + k] : 0.0f;
        }
    }
    __syncthreads();
    // 4 warps: warp w handles 16 rows (w*16..w*16+15) × all 64 cols (8 n-fragments)
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> c[4];
    #pragma unroll
    for (int f = 0; f < 4; f++) wmma::fill_fragment(c[f], 0.0f);
    #pragma unroll
    for (int k0 = 0; k0 < d; k0 += CA_TF_K) {
        // reload tiles per k-chunk (d=128 → 4 chunks); float4 stage for the
        // k-major contiguous slice [k0, k0+CA_TF_K) (M02), scalar fallback otherwise
        __syncthreads();
        if ((d & 3) == 0) {
            const float4* q4 = (const float4*)Q;
            const float4* k4 = (const float4*)K;
            int d4 = d >> 2;
            const int nz = k0 >> 2;              // first f4 inside this chunk
            // chunk f4 count: CA_TF_K/4, clamped to what remains of the row
            // (d may be < CA_TF_K, e.g. the M=3 d=16 edge case)
            const int cf4 = (d4 - nz) < (CA_TF_K / 4) ? (d4 - nz) : (CA_TF_K / 4);
            for (int idx = tid; idx < CA_TF_M * cf4; idx += 128) {
                int m = idx / cf4, f4 = idx % cf4;
                int gm = row0 + m;
                bool in = (gm < M);
                float4 v = in ? q4[(size_t)gm * d4 + nz + f4]
                              : make_float4(0.f, 0.f, 0.f, 0.f);
                *(float4*)&As[m][f4 * 4] = v;
            }
            for (int idx = tid; idx < CA_TF_N * cf4; idx += 128) {
                int n = idx / cf4, f4 = idx % cf4;
                int gn = col0 + n;
                bool in = (gn < M);
                float4 v = in ? k4[(size_t)gn * d4 + nz + f4]
                              : make_float4(0.f, 0.f, 0.f, 0.f);
                *(float4*)&Bs[n][f4 * 4] = v;
            }
        } else {
            for (int idx = tid; idx < CA_TF_M * CA_TF_K; idx += 128) {
                int m = idx / CA_TF_K, k = idx % CA_TF_K;
                int gm = row0 + m, gk = k0 + k;
                As[m][k] = (gm < M && gk < d) ? Q[(size_t)gm * d + gk] : 0.0f;
            }
            for (int idx = tid; idx < CA_TF_N * CA_TF_K; idx += 128) {
                int n = idx / CA_TF_K, k = idx % CA_TF_K;
                int gn = col0 + n, gk = k0 + k;
                Bs[n][k] = (gn < M && gk < d) ? K[(size_t)gn * d + gk] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int f = 0; f < 4; f++) {
            #pragma unroll
            for (int ks = 0; ks < CA_TF_K; ks += 8) {
                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> b;
                wmma::load_matrix_sync(a, &As[warp * 16][ks], CA_TF_K);
                wmma::load_matrix_sync(b, &Bs[f * 16][ks], CA_TF_K);
                wmma::mma_sync(c[f], a, b, c[f]);
            }
        }
    }
    // accumulator direct-store: m16n16k8 tf32 C layout — 8 regs/lane:
    // groups {0,4} -> row lane/4, cols (lane%4)*2; groups {1,5} -> row lane/4+8;
    // each pair covers cols j and j+1 (from the n8 halves at c[0..3], c[4..7])
    {
        int lane = tid & 31;
        int r0 = lane / 4, cq = (lane % 4) * 2;
        #pragma unroll
        for (int f = 0; f < 4; f++) {
            // m16n16k8 C = two m16n8k8 halves; lane regs per half:
            // {0,1} row r0, {2,3} row r0+8; cols cq, cq+1 (+8 for second half)
            const int roff[4] = {0, 0, 8, 8};
            const int coff[4] = {0, 1, 0, 1};
            #pragma unroll
            for (int nh = 0; nh < 2; nh++) {
                #pragma unroll
                for (int g = 0; g < 4; g++) {
                    float v = c[f].x[nh * 4 + g];
                    int gm = row0 + warp * 16 + r0 + roff[g];
                    int gn = col0 + f * 16 + nh * 8 + cq + coff[g];
                    if (gm < M && gn < M)
                        S[(size_t)gm * M + gn] = (gn <= gm) ? v * scale : -INFINITY;
                }
            }
        }
    }
}

// launcher: the CUDA-core materialized pipeline (ca_cuda_core_solve in
// solution_common.cuh) calls this — the tf32 WMMA QK of that pipeline.
void ca_qk_launch(const float* Q, const float* K, float* S, int M, int d, float scale) {
    dim3 qkgrid((M + CA_TF_N - 1) / CA_TF_N, (M + CA_TF_M - 1) / CA_TF_M);
    ca_qk_kernel<<<qkgrid, 128>>>(Q, K, S, M, d, scale);
}

#include "solution_common.cuh"

// sm_90/sm_100 dispatch: the materialized-score pipeline for EVERY shape
// (mma.sync tf32 PTX is ptxas-rejected on sm_90; no H100/B200 on this box
// to validate a sm_100 tensor path — the family's established split).
extern "C" void solve(const float* Q, const float* K, const float* V,
                      float* output, int M, int d) {
    ca_cuda_core_solve(Q, K, V, output, M, d);
}
