// NVFP4 matrix multiplication (LeetGPU #89, hard): y (fp16) = alpha * x_fp4-decoded
// x w_fp4-decoded^T with per-16-block E4M3 scales on both operands. Perf shape
// M=2048, N=18432, K=3072 (232 GFLOP in fp32 accumulate).
//
// Design: the regblock SGEMM (fp32 accumulate) with both decodes folded into the
// smem staging — the #140 fp8-block-scaled-gemm structure generalized to two LUTs
// and a 16-element scale block:
//   x[m,k] = fp4_lut[nibble(x_q[m,k])] * e4m3_lut[x_scales[m][k/16]]
//   w[n,k] = fp4_lut[nibble(w_q[n,k])] * e4m3_lut[w_scales[n][k/16]]
//   y[m,n] = alpha * sum_k x[m,k] * w[n,k]
// BK=16 equals the scale block, so each (row, k-tile) pair reads exactly one
// scale byte per row — no intra-tile scale splitting. The packed nibble decode
// (high nibble = even k, low nibble = odd k) happens in the staging loop with a
// 16-entry fp4 table in smem. w is N x K (reduction over K, B operand read
// transposed — As[k][m] / Bs[k][n] layout as in #140/#155). Both LUTs are built
// once per process into __device__ arrays; each block stages them into smem.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <vector>
#include <stdint.h>

#define F4M 64
#define F4N 64
#define F4K 16
#define F4RT 4

// fp4 E2M1 decode: 16 floats (statement table).
__device__ float fp4_e2m1_lut[16];
// e4m3 (fn) decode: 256 floats.
__device__ float fp4_e4m3_lut[256];

__global__ void fp4_build_lut_kernel() {
    if (threadIdx.x < 16) {
        // statement nibble table: 0..7 -> {0, .5, 1, 1.5, 2, 3, 4, 6}, 8..15 negated
        static const float tbl[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        float v = tbl[threadIdx.x & 7u];
        fp4_e2m1_lut[threadIdx.x] = (threadIdx.x & 8u) ? -v : v;
    }
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < 256) {
        unsigned sign = (b >> 7) & 1u;
        unsigned exp = (b >> 3) & 0xFu;
        unsigned man = b & 7u;
        float v;
        if (exp == 0) {
            v = (float)man / 8.0f * 0.015625f;         // subnormal: man/8 * 2^-6
        } else if (exp == 15 && man == 7) {
            v = CUDART_NAN_F;                          // inputs finite; unused
        } else {
            v = (1.0f + (float)man / 8.0f) * exp2f((float)exp - 7.0f);
        }
        fp4_e4m3_lut[b] = sign ? -v : v;
    }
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

// y[m][n] = alpha * sum_k x(m,k)*w(n,k); x M x K fp4-packed, w N x K fp4-packed,
// per-row 16-block e4m3 scales.
__global__ void __launch_bounds__(256)
fp4_gemm_kernel(const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_scales,
                const uint8_t* __restrict__ w_q, const uint8_t* __restrict__ w_scales,
                float alpha, __half* __restrict__ y, int M, int N, int K,
                const int* __restrict__ tile_order) {
    __shared__ float As[F4K][F4M + 1];   // As[k][m] = x-value of row0+m at k0+k
    __shared__ float Bs[F4K][F4N + 1];   // Bs[k][n] = w-value of col0+n at k0+k
    __shared__ float s_f4[16], s_e3[256];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int nth = blockDim.x * blockDim.y;
    const int linear = tile_order ? tile_order[blockIdx.x + blockIdx.y * gridDim.x]
                                  : (blockIdx.x + blockIdx.y * gridDim.x);
    const int row0 = (linear / gridDim.x) * F4M;
    const int col0 = (linear % gridDim.x) * F4N;
    for (int i = tid; i < 256; i += nth) s_e3[i] = fp4_e4m3_lut[i];
    if (tid < 16) s_f4[tid] = fp4_e2m1_lut[tid];
    __syncthreads();
    float acc[F4RT][F4RT];
    #pragma unroll
    for (int i = 0; i < F4RT; i++)
        #pragma unroll
        for (int j = 0; j < F4RT; j++) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += F4K) {
        int kblk = k0 >> 4;                          // k0/16: scale block index
        // stage A: one thread per packed byte pair; decode high (even k) and
        // low (odd k) nibbles, each scaled by its row's block scale
        for (int idx = tid; idx < F4M * (F4K / 2); idx += nth) {
            int m = idx / (F4K / 2), kb = idx % (F4K / 2);
            int gm = row0 + m, gk = k0 + 2 * kb;
            float va = 0.0f, vb = 0.0f;
            uint8_t sA = (gm < M) ? x_scales[(size_t)gm * (K / 16) + kblk] : 0;
            float scA = s_e3[sA];
            if (gm < M) {
                uint8_t p = x_q[(size_t)gm * (K / 2) + gk / 2];
                va = s_f4[(p >> 4) & 0xF] * scA;
                vb = s_f4[p & 0xF] * scA;
            }
            As[2 * kb][m] = va;
            As[2 * kb + 1][m] = vb;
        }
        // stage B: same coalescing along w's rows
        for (int idx = tid; idx < F4N * (F4K / 2); idx += nth) {
            int n = idx / (F4K / 2), kb = idx % (F4K / 2);
            int gn = col0 + n, gk = k0 + 2 * kb;
            float va = 0.0f, vb = 0.0f;
            uint8_t sB = (gn < N) ? w_scales[(size_t)gn * (K / 16) + kblk] : 0;
            float scB = s_e3[sB];
            if (gn < N) {
                uint8_t p = w_q[(size_t)gn * (K / 2) + gk / 2];
                va = s_f4[(p >> 4) & 0xF] * scB;
                vb = s_f4[p & 0xF] * scB;
            }
            Bs[2 * kb][n] = va;
            Bs[2 * kb + 1][n] = vb;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < F4K; kk++) {
            float ar[F4RT], br[F4RT];
            #pragma unroll
            for (int i = 0; i < F4RT; i++) ar[i] = As[kk][ty * F4RT + i];
            #pragma unroll
            for (int j = 0; j < F4RT; j++) br[j] = Bs[kk][tx * F4RT + j];
            #pragma unroll
            for (int i = 0; i < F4RT; i++)
                #pragma unroll
                for (int j = 0; j < F4RT; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < F4RT; i++) {
        int gm = row0 + ty * F4RT + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < F4RT; j++) {
            int gn = col0 + tx * F4RT + j;
            if (gn < N) y[(size_t)gm * N + gn] = __float2half(alpha * acc[i][j]);
        }
    }
}

static bool fp4_lut_ready = false;

// x_q, x_scales, w_q, w_scales, y are device pointers
extern "C" void solve(const uint8_t* x_q, const uint8_t* x_scales, const uint8_t* w_q,
                      const uint8_t* w_scales, float alpha, __half* y, int M, int N, int K) {
    if (!fp4_lut_ready) {
        fp4_build_lut_kernel<<<1, 256>>>();
        fp4_lut_ready = true;
    }
    dim3 block(16, 16);
    dim3 grid((N + F4N - 1) / F4N, (M + F4M - 1) / F4M);
    ensure_hilbert_order(grid.x, grid.y);
    fp4_gemm_kernel<<<grid, block>>>(x_q, x_scales, w_q, w_scales, alpha, y, M, N, K, g_hb);
    cudaDeviceSynchronize();
}
