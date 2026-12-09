// FP8 block-scaled GEMM (LeetGPU #140, hard): y (fp16) = x fp8-decoded x w fp8-decoded
// transposed, with per-128-element-block fp32 scales on both operands. Perf shape
// M=2048, N=4096, K=4096 (34.4 GFLOP in fp32 accumulate; inputs 16.8M fp8 bytes).
//
// Two paths:
//  1. sm_121 TENSOR path (round 19, __CUDA_ARCH__ == 1210): the raw e4m3 bytes
//     ARE the mma operands — mma.sync.m16n8k32.f32.e4m3.e4m3.f32 computes the
//     32-k partial dots with exact products and an f32 accumulator, and the
//     per-128-block scales multiply each partial result OUTSIDE the mma
//     (scale*e4m3 is generally off-grid, so no operand folding). The 2026-12-01
//     "QMMA write-back hazard" adjudication was a LAYOUT bug, not silicon: the
//     e4m3 A/B fragment layout differs from every f16/IMMA tile in this repo
//     (see the probe notes below); with the corrected layout the path is exact.
//     Tile 128x128, 8 warps (one 16-row band each, 16 n-fragments), TK=64
//     k-chunk per staging pass (consumed as 2 k32 mma steps), W11 Hilbert
//     tile order. Scales hoisted per 128-block: TK=64 divides the block, so
//     each pass reads one scale per row.
//  2. CUDA-core regblock fallback (arch-independent): E4M3 decode folded into
//     the smem staging via a 256-entry float LUT, per-block scale multiplied
//     into the staged tile, epilogue to half. BK=16 never straddles a
//     128-element block boundary. This remains the exact path for every shape
//     the tensor path doesn't cover (M or N < 128, any K-multiple-of-128
//     works but small shapes keep the proven route) and for sm_90/sm_100.
//
// sm_121 e4m3 fragment layouts (delta-probed on GB10, single-byte sweeps +
// full random-matrix exactness check, round 19):
//   A: av[0..3] = (row mrow, k 4t), (row mrow+8, k 4t),
//                  (row mrow, k 16+4t), (row mrow+8, k 16+4t)
//      — the row-fold and the k-half-fold are SEPARATE registers (j&1 -> row,
//        j>>1 -> k+16), NOT the (row, k) pair-fold of the f16 tile.
//   B: bv[0..1] = (col g, k 4t), (col g, k 16+4t)
//   D: standard m16n8 map: d0/d1 = row g, cols 2t/2t+1; d2/d3 = row g+8.
// The probes that established this: with the f16-style (row,k)-pair A layout,
// every D row of a half lights for ANY byte in the opposite half's k-window —
// the warp-uniform "hazard" signature; the w8a8-style quad layout passes a
// full random-matrix exactness check (bad=0 vs a double reference).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <vector>
#include <stdint.h>

#define FBM 64
#define FBN 64
#define FBK 16
#define FRT 4

// E4M3 (fn variant) decode table: 256 floats. Built by a tiny kernel at first use.
__device__ float e4m3_lut[256];

__global__ void build_lut_kernel() {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= 256) return;
    unsigned sign = (b >> 7) & 1u;
    unsigned exp = (b >> 3) & 0xFu;
    unsigned man = b & 7u;
    float v;
    if (exp == 0) {
        v = (float)man / 8.0f * 0.015625f;           // subnormal: man/8 * 2^-6
    } else if (exp == 15 && man == 7) {
        v = CUDART_NAN_F;                            // 0x7F/0xFF = NaN (inputs finite)
    } else {
        v = (1.0f + (float)man / 8.0f) * exp2f((float)exp - 7.0f);
    }
    e4m3_lut[b] = sign ? -v : v;
}


// W11 Hilbert d2xy (Warren, Hacker's Delight 7-2) + cached tile-order table:
// concurrent CTAs share both A-row and B-column tiles in L2 (24 MB on GB10).
static void hilbert_d2xy(int s, unsigned d, int* xp, int* yp) {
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
static int g_hb_gx = 0, g_hb_gy = 0;
static int* g_hb = nullptr;
static size_t g_hb_cap = 0;
static void ensure_hilbert_order(int gx, int gy) {
    if (gx == g_hb_gx && gy == g_hb_gy && g_hb) return;
    int side = 1, s = 0;
    while (side < gx || side < gy) { side <<= 1; s++; }
    size_t need = (size_t)gx * gy;
    if (need > g_hb_cap) {
        if (g_hb) cudaFree(g_hb);
        g_hb_cap = need + need / 2;
        cudaMalloc(&g_hb, g_hb_cap * 4);
    }
    std::vector<int> ho;
    ho.reserve(need);
    for (unsigned d = 0; d < (unsigned)side * side && (int)ho.size() < (int)need; d++) {
        int x, y;
        hilbert_d2xy(s, d, &x, &y);
        if (x < gx && y < gy) ho.push_back(y * gx + x);
    }
    cudaMemcpy(g_hb, ho.data(), need * 4, cudaMemcpyHostToDevice);
    g_hb_gx = gx; g_hb_gy = gy;
}

// y[m][n] = sum_k x(m,k)*w(n,k); x M x K fp8, w N x K fp8 (both row-major, reduction
// over K — the B operand is the N x K matrix read transposed)
__global__ void __launch_bounds__(256)
fp8_gemm_kernel(const uint8_t* __restrict__ x_q, const float* __restrict__ x_scales,
                const uint8_t* __restrict__ w_q, const float* __restrict__ w_scales,
                __half* __restrict__ y, int M, int N, int K,
                const int* __restrict__ tile_order) {
    __shared__ float As[FBK][FBM + 1];   // As[k][m] = x-value of token row0+m at k0+k
    __shared__ float Bs[FBK][FBN + 1];   // Bs[k][n] = w-value of out-row col0+n at k0+k
    __shared__ float s_lut[256];         // smem copy of the decode LUT
    __shared__ float s_xs[FBM], s_ws[FBN];  // per-row scales for THIS k-block group
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int nth = blockDim.x * blockDim.y;
    const int linear = tile_order ? tile_order[blockIdx.x + blockIdx.y * gridDim.x]
                                  : (blockIdx.x + blockIdx.y * gridDim.x);
    const int row0 = (linear / gridDim.x) * FBM;
    const int col0 = (linear % gridDim.x) * FBN;
    for (int i = tid; i < 256; i += nth) s_lut[i] = e4m3_lut[i];
    __syncthreads();
    float acc[FRT][FRT];
    #pragma unroll
    for (int i = 0; i < FRT; i++)
        #pragma unroll
        for (int j = 0; j < FRT; j++) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += FBK) {
        int kblk = k0 >> 7;                          // k0/128: scale block index
        // per-row scales for this k-block (one global read per row, not per element)
        for (int i = tid; i < FBM; i += nth) {
            int gm = row0 + i;
            s_xs[i] = (gm < M) ? x_scales[(size_t)gm * (K / 128) + kblk] : 0.0f;
        }
        for (int i = tid; i < FBN; i += nth) {
            int gn = col0 + i;
            s_ws[i] = (gn < N) ? w_scales[(size_t)gn * (K / 128) + kblk] : 0.0f;
        }
        __syncthreads();
        // stage A: threads sweep consecutive k for one m (coalesced 16-byte runs
        // along the row), then write the transposed smem tile
        for (int idx = tid; idx < FBM * FBK; idx += nth) {
            int m = idx / FBK, k = idx % FBK;
            int gm = row0 + m, gk = k0 + k;
            float v = 0.0f;
            if (gm < M && gk < K) {
                v = s_lut[x_q[(size_t)gm * K + gk]] * s_xs[m];
            }
            As[k][m] = v;
        }
        // stage B: same coalescing along w's rows
        for (int idx = tid; idx < FBN * FBK; idx += nth) {
            int n = idx / FBK, k = idx % FBK;
            int gn = col0 + n, gk = k0 + k;
            float v = 0.0f;
            if (gn < N && gk < K) {
                v = s_lut[w_q[(size_t)gn * K + gk]] * s_ws[n];
            }
            Bs[k][n] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < FBK; kk++) {
            float ar[FRT], br[FRT];
            #pragma unroll
            for (int i = 0; i < FRT; i++) ar[i] = As[kk][ty * FRT + i];
            #pragma unroll
            for (int j = 0; j < FRT; j++) br[j] = Bs[kk][tx * FRT + j];
            #pragma unroll
            for (int i = 0; i < FRT; i++)
                #pragma unroll
                for (int j = 0; j < FRT; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < FRT; i++) {
        int gm = row0 + ty * FRT + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < FRT; j++) {
            int gn = col0 + tx * FRT + j;
            if (gn < N) y[(size_t)gm * N + gn] = __float2half(acc[i][j]);
        }
    }
}

#if __CUDA_ARCH__ == 0 || __CUDA_ARCH__ == 1210
// ---------------------------------------------------------------------------
// ROUND-19 TENSOR PATH (sm_121 only): raw-e4m3 mma, scales outside.
#define T8B 128   // tile rows (M)
#define T8N 128   // tile cols (N)
#define T8K 64    // k staged per pass (2 mma k32 steps)

__device__ __forceinline__ void f8_mma_e4m3(float* d, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
}

__global__ void __launch_bounds__(256)
f8_mma_kernel(const uint8_t* __restrict__ x_q, const float* __restrict__ x_scales,
              const uint8_t* __restrict__ w_q, const float* __restrict__ w_scales,
              __half* __restrict__ y, int M, int N, int K,
              const int* __restrict__ tile_order) {
    __shared__ uint8_t sA[T8B][T8K];
    __shared__ uint8_t sB[T8N][T8K];
    __shared__ float s_xs[T8B], s_ws[T8N];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int linear = tile_order ? tile_order[blockIdx.x + blockIdx.y * gridDim.x]
                                 : (blockIdx.x + blockIdx.y * gridDim.x);
    const int row0 = (linear / gridDim.x) * T8B;
    const int col0 = (linear % gridDim.x) * T8N;
    const int nsb = K >> 7;   // scale blocks per row (K % 128 == 0 per spec)

    float acc[16][4];
    #pragma unroll
    for (int f = 0; f < 16; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) acc[f][e] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += T8K) {
        const int kb = k0 >> 7;   // scale-block index: T8K divides 128
        // stage A/B as 4B words along k (the only contiguous direction in
        // both row-major matrices); out-of-range rows/k zero-padded — the
        // padding contributes 0 to every dot
        for (int idx = tid; idx < T8B * (T8K / 4); idx += 256) {
            int m = idx / (T8K / 4), k4 = (idx % (T8K / 4)) * 4;
            int gm = row0 + m, gk = k0 + k4;
            uint32_t v = 0;
            if (gm < M) {
                if (gk + 4 <= K) v = *(const uint32_t*)(x_q + (size_t)gm * K + gk);
                else {
                    #pragma unroll
                    for (int e = 0; e < 4; e++)
                        if (gk + e < K) v |= (uint32_t)x_q[(size_t)gm * K + gk + e] << (8 * e);
                }
            }
            *(uint32_t*)&sA[m][k4] = v;
        }
        for (int idx = tid; idx < T8N * (T8K / 4); idx += 256) {
            int n = idx / (T8K / 4), k4 = (idx % (T8K / 4)) * 4;
            int gn = col0 + n, gk = k0 + k4;
            uint32_t v = 0;
            if (gn < N) {
                if (gk + 4 <= K) v = *(const uint32_t*)(w_q + (size_t)gn * K + gk);
                else {
                    #pragma unroll
                    for (int e = 0; e < 4; e++)
                        if (gk + e < K) v |= (uint32_t)w_q[(size_t)gn * K + gk + e] << (8 * e);
                }
            }
            *(uint32_t*)&sB[n][k4] = v;
        }
        // hoisted per-row scales for this 128-block (one global read per row)
        for (int i = tid; i < T8B; i += 256) {
            int gm = row0 + i;
            s_xs[i] = (gm < M) ? x_scales[(size_t)gm * nsb + kb] : 0.0f;
        }
        for (int i = tid; i < T8N; i += 256) {
            int gn = col0 + i;
            s_ws[i] = (gn < N) ? w_scales[(size_t)gn * nsb + kb] : 0.0f;
        }
        __syncthreads();
        const int mrow = warp * 16 + g;
        const float sx0 = s_xs[mrow], sx1 = s_xs[mrow + 8];
        #pragma unroll
        for (int ks = 0; ks < T8K; ks += 32) {
            // A fragment (probed layout): row-fold and k-half-fold are
            // SEPARATE registers — (row, row+8, k+16) quad per lane
            uint32_t av[4];
            av[0] = *(const uint32_t*)&sA[mrow][ks + 4 * t];
            av[1] = *(const uint32_t*)&sA[mrow + 8][ks + 4 * t];
            av[2] = *(const uint32_t*)&sA[mrow][ks + 16 + 4 * t];
            av[3] = *(const uint32_t*)&sA[mrow + 8][ks + 16 + 4 * t];
            #pragma unroll
            for (int f = 0; f < 16; f++) {
                int ncol = f * 8 + g;
                uint32_t bv[2];
                bv[0] = *(const uint32_t*)&sB[ncol][ks + 4 * t];
                bv[1] = *(const uint32_t*)&sB[ncol][ks + 16 + 4 * t];
                float d[4];
                f8_mma_e4m3(d, av, bv);
                // d = the exact 32-k partial dot of the raw e4m3 values; the
                // block scales apply OUTSIDE the mma, at the D CELL (the D
                // cells live at cols 2t/2t+1 — the scale index follows the
                // D cell, never the fragment lane)
                float sw0 = s_ws[f * 8 + 2 * t];
                float sw1 = s_ws[f * 8 + 2 * t + 1];
                acc[f][0] += (sx0 * sw0) * d[0];
                acc[f][1] += (sx0 * sw1) * d[1];
                acc[f][2] += (sx1 * sw0) * d[2];
                acc[f][3] += (sx1 * sw1) * d[3];
            }
        }
        __syncthreads();
    }
    // epilogue: D-layout row g/g+8, col 2t/2t+1 — every branch stores both
    // members of a d-pair or columns go missing
    #pragma unroll
    for (int f = 0; f < 16; f++) {
        int gm = row0 + warp * 16 + g;
        int gn = col0 + f * 8 + t * 2;
        if (gm < M && gn < N) y[(size_t)gm * N + gn] = __float2half(acc[f][0]);
        if (gm < M && gn + 1 < N) y[(size_t)gm * N + gn + 1] = __float2half(acc[f][1]);
        int gm2 = gm + 8;
        if (gm2 < M && gn < N) y[(size_t)gm2 * N + gn] = __float2half(acc[f][2]);
        if (gm2 < M && gn + 1 < N) y[(size_t)gm2 * N + gn + 1] = __float2half(acc[f][3]);
    }
}
#endif  // __CUDA_ARCH__ == 0 || 1210

static bool lut_ready = false;

// x_q, x_scales, w_q, w_scales, y are device pointers
extern "C" void solve(const uint8_t* x_q, const float* x_scales, const uint8_t* w_q,
                      const float* w_scales, __half* y, int M, int N, int K) {
    if (!lut_ready) {
        build_lut_kernel<<<1, 256>>>();
        lut_ready = true;
    }
#if __CUDA_ARCH__ == 0 || __CUDA_ARCH__ == 1210
    // round-19 tensor path: full 128x128 tiles only (covers the perf shape);
    // smaller M/N keep the exact regblock fallback below
    if (M >= 128 && N >= 128) {
        dim3 tgrid((N + T8N - 1) / T8N, (M + T8B - 1) / T8B);
        ensure_hilbert_order(tgrid.x, tgrid.y);
        f8_mma_kernel<<<tgrid, 256>>>(x_q, x_scales, w_q, w_scales, y, M, N, K, g_hb);
        cudaDeviceSynchronize();
        return;
    }
#endif
    dim3 block(16, 16);
    dim3 grid((N + FBN - 1) / FBN, (M + FBM - 1) / FBM);
    ensure_hilbert_order(grid.x, grid.y);
    fp8_gemm_kernel<<<grid, block>>>(x_q, x_scales, w_q, w_scales, y, M, N, K, g_hb);
    cudaDeviceSynchronize();
}
