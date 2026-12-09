// INT4 Weight-Only Quantized MatMul (LeetGPU #81):
//   y(M,N) = x(M,K) fp16 · dequant(w_q, scales)
// w_q (N, K/2) uint8 packs two int4 values per byte: HIGH nibble = w[2i],
// LOW nibble = w[2i+1]; signed value = nibble − 8 (range [-8,7]).
// scales (N, K/group_size) fp16, one scale per group of group_size weights.
// Reference dequantizes to fp32 and matmuls in fp32 → fp16 out. tol 0.01.
// Perf: M=N=K=4096, group_size=128.
//
// Two paths (round 19):
//  1. sm_121 TENSOR path (below, __CUDA_ARCH__ == 1210): the W4A16 split
//     decomposition on the f16 tensor cores — y = sum_g s_w,g · (x · n)_g.
//     x stays fp16 EXACTLY as the A operand of mma.sync m16n8k16
//     f16.f16.f32; B = the nibble values (nibble − 8) as fp16 (integers
//     [-8,7] are fp16-exact); the mma products are exact and accumulate
//     in fp32; the per-group scale is applied OUTSIDE the mma when a
//     group boundary is crossed. Group scales can't fold into the B
//     operand (scale·n is off the fp16 grid for most scales) — the same
//     outside-the-mma rescale as the fp4-emulation kernel.
//  2. CUDA-core regblock (arch-independent fallback, below): the original
//     32x32 register-blocked GEMM with dequant fused into the B-load.
//     Kept for every shape the tensor path doesn't cover (small M/N,
//     group_size 2/4/8, any arch != sm_121).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if __CUDA_ARCH__ == 0 || __CUDA_ARCH__ == 1210
// ---------------------------------------------------------------------------
// ROUND-19 TENSOR PATH (sm_121 only): W4A16 via f16 mma, scales outside.
// GB10 has no s4 mma (tcgen05-only formats; probed for fp4 in round 19)
// and x cannot be quantized (s8/e4m3 activation quantization fails the
// harness tolerance 0.05/0.01 by ~10x in Monte-Carlo — W4A16 is
// weight-ONLY, the activation stays fp16). But x fp16 is EXACT as the f16
// mma A operand and (n−8) is exact as the B operand, so the mma computes
// the 16-k partial dots exactly and the fp32 accumulation + fp16 store
// matches the shipped kernel's error profile (split-decomposition probe:
// fails 0/300, max err 0.0153 — identical to the fp32-FMA reference).
// Tile 128x128, 8 warps (16-row band each, 16 n-fragments), BK=16 k-chunk
// per staging pass, Hilbert tile order (L2 reuse), scales hoisted per
// group (group_size/16 passes share one s_sw row).
// Fragment layouts delta-probed on GB10 (single-byte sweeps, /tmp/i4probe):
//   A: a_j -> row = g + 8*(j&1), k = 4t + 2*(j>>1) + byte
//      (differs from the sm_100 gemm kernel's assumption — row and k-fold
//       are SWAPPED; probe-caught)
//   B: b_j -> col = g,           k = 4t + 2*j + byte
//   D: row = g + 8*(e>>1), col = f*8 + 2t + (e&1)
// Probe-caught bugs: (1) the mma C operand MUST be zero-initialized (D =
// A·B + C; leaving d[] uninitialized contaminates every fragment after
// the first); (2) the B staging byte index within an 8-byte slice is
// q>>2 / (q&3), not q>>1 / (q&1) (the wrong split silently decodes
// bytes 0,1,4,5 only).
#define I4TB 128
#define I4TN 128
#define I4BK 16

__device__ __forceinline__ void i4_mma_f16(float* d, const unsigned* a, const unsigned* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

__global__ void __launch_bounds__(256)
i4_w4a16_f16mma_kernel(const half* __restrict__ x, const unsigned char* __restrict__ w_q,
                       const half* __restrict__ scales, half* __restrict__ y,
                       int M, int N, int K, int group_size,
                       const int* __restrict__ tile_order) {
    __shared__ __align__(16) half sA[I4TB][I4BK];
    __shared__ __align__(16) half sB[I4TN][I4BK];
    __shared__ float s_sw[I4TN];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int linear = tile_order[blockIdx.x + blockIdx.y * gridDim.x];
    const int row0 = (linear / gridDim.x) * I4TB;
    const int col0 = (linear % gridDim.x) * I4TN;
    const int K2 = K >> 1;                 // packed bytes per w row
    const int nsg = K / group_size;        // scales per w row

    float acc[16][4];
    #pragma unroll
    for (int f = 0; f < 16; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) acc[f][e] = 0.0f;

    int scale_pass_ctr = 0;
    for (int k0 = 0; k0 < K; k0 += I4BK) {
        // group scales: one row per group, hoisted — group_size/16 passes
        // reuse it (g=128 -> 8 passes; g=16 -> 1)
        if (scale_pass_ctr == 0) {
            int grp = k0 / group_size;
            for (int n = tid; n < I4TN; n += 256) {
                int gn = col0 + n;
                s_sw[n] = (gn < N) ? __half2float(scales[(size_t)gn * nsg + grp]) : 0.0f;
            }
            scale_pass_ctr = group_size / I4BK;
        }
        scale_pass_ctr--;
        // stage A (x rows, fp16): 8 halves per thread-iteration; the
        // per-half edge path zero-pads (padding contributes 0 to every dot)
        for (int idx = tid; idx < I4TB * (I4BK / 8); idx += 256) {
            int m = idx / (I4BK / 8), kb = idx % (I4BK / 8);
            int gm = row0 + m, gk = k0 + 8 * kb;
            uint4 v = {0, 0, 0, 0};
            if (gm < M && gk + 7 < K)
                v = *(const uint4*)(x + (size_t)gm * K + gk);
            else if (gm < M) {
                #pragma unroll
                for (int e = 0; e < 8; e++) {
                    unsigned short h = 0;
                    if (gk + e < K) h = *(const unsigned short*)&x[(size_t)gm * K + gk + e];
                    unsigned* w = &v.x + (e >> 1);
                    *w |= (unsigned)h << (16 * (e & 1));
                }
            }
            *(uint4*)&sA[m][8 * kb] = v;
        }
        // stage B (weight columns): nibbles decoded arithmetically to
        // (nibble − 8) fp16 — HIGH nibble = even k, LOW = odd k. Per-byte
        // global loads (a vector load of the 8-byte slice faults as
        // misaligned even though the address math is 8B-aligned — the
        // coalesced per-byte path issues the same sectors).
        for (int idx = tid; idx < I4TN * (I4BK / 8); idx += 256) {
            int n = idx / (I4BK / 8), kb = idx % (I4BK / 8);
            int gn = col0 + n, gk = k0 + 8 * kb;
            uint4 v = {0, 0, 0, 0};
            if (gn < N && gk + 7 < K) {
                unsigned pw[2] = {0, 0};
                #pragma unroll
                for (int b = 0; b < 8; b++) {
                    unsigned char byt = w_q[(size_t)gn * K2 + (gk >> 1) + b];
                    pw[b >> 2] |= (unsigned)byt << (8 * (b & 3));
                }
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    unsigned byte = (pw[q >> 2] >> (8 * (q & 3))) & 0xFF;
                    half hi = __float2half((float)((byte >> 4) & 0xF) - 8.0f);
                    half lo = __float2half((float)(byte & 0xF) - 8.0f);
                    (&v.x)[q] = (unsigned)*(const unsigned short*)&hi
                              | ((unsigned)*(const unsigned short*)&lo << 16);
                }
            }
            *(uint4*)&sB[n][8 * kb] = v;
        }
        __syncthreads();
        // A fragment (probed layout): rows g/g+8 of the warp's band,
        // k-quads folded by j
        const int mrow = warp * 16 + g;
        unsigned av[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int row = mrow + 8 * (j & 1);
            int kbase = t * 4 + 2 * (j >> 1);
            unsigned v = 0;
            #pragma unroll
            for (int bp = 0; bp < 2; bp++)
                v |= (unsigned)*(const unsigned short*)&sA[row][kbase + bp] << (16 * bp);
            av[j] = v;
        }
        #pragma unroll
        for (int f = 0; f < 16; f++) {
            int ncol = f * 8 + g;
            unsigned bv[2];
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                int kbase = t * 4 + 2 * j;
                unsigned v = 0;
                #pragma unroll
                for (int bp = 0; bp < 2; bp++)
                    v |= (unsigned)*(const unsigned short*)&sB[ncol][kbase + bp] << (16 * bp);
                bv[j] = v;
            }
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};   // C = 0 (probe-caught)
            i4_mma_f16(d, av, bv);
            // D cells are (row g/g+8, cols 2t/2t+1) — the scale index
            // follows the D CELL, not the fragment lane
            float sw0 = s_sw[f * 8 + 2 * t];
            float sw1 = s_sw[f * 8 + 2 * t + 1];
            acc[f][0] += sw0 * d[0];
            acc[f][1] += sw1 * d[1];
            acc[f][2] += sw0 * d[2];
            acc[f][3] += sw1 * d[3];
        }
        __syncthreads();
    }
    // epilogue: D-layout row = g (+8 for e>=2), col = 2t + (e&1) — every
    // branch stores both members of a d-pair or columns go missing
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

// W11 Hilbert d2xy (Warren, Hacker's Delight 7-2) + cached tile order —
// same host code as the other round-18/19 tensor kernels.
static void i4_hilbert_d2xy(int s, unsigned d, int* xp, int* yp) {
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
static int i4_hb_gx = 0, i4_hb_gy = 0;
static int* i4_hb = nullptr;
static size_t i4_hb_cap = 0;
static void i4_ensure_hilbert_order(int gx, int gy) {
    if (gx == i4_hb_gx && gy == i4_hb_gy && i4_hb) return;
    int side = 1, s = 0;
    while (side < gx || side < gy) { side <<= 1; s++; }
    size_t need = (size_t)gx * gy;
    if (i4_hb_cap < need) {
        if (i4_hb) cudaFree(i4_hb);
        i4_hb_cap = need + need / 2;
        cudaMalloc(&i4_hb, i4_hb_cap * 4);
    }
    int* h = (int*)malloc(need * 4);
    size_t cnt = 0;
    for (unsigned d = 0; d < (unsigned)side * side && cnt < need; d++) {
        int xx, yy;
        i4_hilbert_d2xy(s, d, &xx, &yy);
        if (xx < gx && yy < gy) h[cnt++] = yy * gx + xx;
    }
    cudaMemcpy(i4_hb, h, need * 4, cudaMemcpyHostToDevice);
    free(h);
    i4_hb_gx = gx; i4_hb_gy = gy;
}
#endif  // __CUDA_ARCH__ == 0 || 1210

// ---------------------------------------------------------------------------
// CUDA-core regblock (arch-independent fallback; the only path on
// sm_90/sm_100 and for every edge shape).
#define TILE 32
#define RB 4

__global__ void int4_gemm_kernel(const half* x, const unsigned char* w_q, const half* scales,
                                 half* y, int M, int N, int K, int group_size) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];  // dequantized B tile
    int block_m = blockIdx.y * TILE, block_n = blockIdx.x * TILE;
    int tx = threadIdx.x, ty = threadIdx.y;
    float acc[RB][RB];
#pragma unroll
    for (int i = 0; i < RB; i++)
#pragma unroll
        for (int j = 0; j < RB; j++) acc[i][j] = 0.0f;

    int num_tiles = (K + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; t++) {
#pragma unroll
        for (int i = 0; i < RB; i++) {
            int row = block_m + ty * RB + i, col = t * TILE + tx * RB;
#pragma unroll
            for (int j = 0; j < RB; j++)
                As[ty * RB + i][tx * RB + j] =
                    (row < M && col + j < K) ? __half2float(x[(size_t)row * K + col + j]) : 0.0f;
            // B tile: rows = K positions, cols = N outputs
            int r2 = t * TILE + ty * RB + i;  // k position
            int c2 = block_n + tx * RB;       // n start
#pragma unroll
            for (int j = 0; j < RB; j++) {
                int n = c2 + j;
                float wv = 0.0f;
                if (r2 < K && n < N) {
                    // packed byte index: w_q[n, r2/2]; high nibble = even k
                    unsigned char byte = w_q[(size_t)n * (K / 2) + r2 / 2];
                    int nib = (r2 & 1) ? (byte & 0xF) : ((byte >> 4) & 0xF);
                    int group = r2 / group_size;
                    float scale = __half2float(scales[(size_t)n * (K / group_size) + group]);
                    wv = (float)(nib - 8) * scale;
                }
                Bs[ty * RB + i][tx * RB + j] = wv;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < TILE; kk++) {
            float a_reg[RB], b_reg[RB];
#pragma unroll
            for (int i = 0; i < RB; i++) a_reg[i] = As[ty * RB + i][kk];
#pragma unroll
            for (int j = 0; j < RB; j++) b_reg[j] = Bs[kk][tx * RB + j];
#pragma unroll
            for (int i = 0; i < RB; i++)
#pragma unroll
                for (int j = 0; j < RB; j++) acc[i][j] += a_reg[i] * b_reg[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RB; i++)
#pragma unroll
        for (int j = 0; j < RB; j++) {
            int r = block_m + ty * RB + i, c = block_n + tx * RB + j;
            if (r < M && c < N) y[(size_t)r * N + c] = __float2half(acc[i][j]);
        }
}

// x, w_q, scales, y are device pointers
extern "C" void solve(const half* x, const unsigned char* w_q, const half* scales, half* y, int M,
                      int N, int K, int group_size) {
#if __CUDA_ARCH__ == 0 || __CUDA_ARCH__ == 1210
    // round-19 tensor path: full 128x128 tiles only, group_size a
    // multiple of the 16-k mma chunk (16/32/64/128 — the spec's powers
    // >= 16); everything else keeps the exact regblock path
    if (M >= 128 && N >= 128 && group_size % 16 == 0) {
        dim3 tgrid((N + I4TN - 1) / I4TN, (M + I4TB - 1) / I4TB);
        i4_ensure_hilbert_order(tgrid.x, tgrid.y);
        i4_w4a16_f16mma_kernel<<<tgrid, 256>>>(x, w_q, scales, y, M, N, K, group_size, i4_hb);
        cudaDeviceSynchronize();
        return;
    }
#endif
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    dim3 block(TILE / RB, TILE / RB);
    int4_gemm_kernel<<<grid, block>>>(x, w_q, scales, y, M, N, K, group_size);
    cudaDeviceSynchronize();
}
