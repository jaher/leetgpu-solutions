// FP8 block-scaled GEMM (LeetGPU #140, hard): y (fp16) = x fp8-decoded x w fp8-decoded
// transposed, with per-128-element-block fp32 scales on both operands. Perf shape
// M=2048, N=4096, K=4096 (34.4 GFLOP in fp32 accumulate; inputs 16.8M fp8 bytes).
//
// Design: the regblock SGEMM (fp32 accumulate, as mandated) with E4M3 decode folded
// into the smem staging: a 256-entry float LUT (built once per process in constant
// memory) turns each byte into its real value, and the per-block scale multiplies the
// staged tile — BK=16 never straddles a 128-element block boundary, so each (row,
// k-tile) pair reads exactly one scale. Epilogue converts to half.
//   x[m,k] = LUT[x_q[m,k]] * x_scales[m][k/128]
//   w[n,k] = LUT[w_q[n,k]] * w_scales[n][k/128]
//   y[m,n] = sum_k x[m,k]*w[n,k]  (w is N x K, so the B operand is w with a K-major
//   read — same regblock shape as dW = X^T dY in #155: As[k][m] = A-operand value,
//   Bs[k][n] = w-value).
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

static bool lut_ready = false;

// x_q, x_scales, w_q, w_scales, y are device pointers
extern "C" void solve(const uint8_t* x_q, const float* x_scales, const uint8_t* w_q,
                      const float* w_scales, __half* y, int M, int N, int K) {
    if (!lut_ready) {
        build_lut_kernel<<<1, 256>>>();
        lut_ready = true;
    }
    dim3 block(16, 16);
    dim3 grid((N + FBN - 1) / FBN, (M + FBM - 1) / FBM);
    ensure_hilbert_order(grid.x, grid.y);
    fp8_gemm_kernel<<<grid, block>>>(x_q, x_scales, w_q, w_scales, y, M, N, K, g_hb);
    cudaDeviceSynchronize();
}
