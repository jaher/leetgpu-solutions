// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// INT4 Weight-Only Quantized MatMul (LeetGPU #81):
//   y(M,N) = x(M,K) fp16 · dequant(w_q, scales)
// w_q (N, K/2) uint8 packs two int4 values per byte: HIGH nibble = w[2i],
// LOW nibble = w[2i+1]; signed value = nibble − 8 (range [-8,7]).
// scales (N, K/group_size) fp16, one scale per group of group_size weights.
// Reference dequantizes to fp32 and matmuls in fp32 → fp16 out. tol 0.01.
// Perf: M=N=K=4096, group_size=128.
//
// Design: register-blocked GEMM where the B-loads dequantize on the fly:
// each thread loads packed bytes for its 4x4 B-tile patch, unpacks nibbles,
// multiplies by the group scale (constant per group — groups aligned to
// tiles when group_size % TILE == 0, true for 128/32), accumulates in fp32.
// fp16 x loaded and converted per element.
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
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    dim3 block(TILE / RB, TILE / RB);
    int4_gemm_kernel<<<grid, block>>>(x, w_q, scales, y, M, N, K, group_size);
    cudaDeviceSynchronize();
}
