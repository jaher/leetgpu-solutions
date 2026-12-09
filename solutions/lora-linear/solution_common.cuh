// Arch-independent CUDA-core implementation, shared by all per-arch files
// (compiled only for their own target). Round 21: the GB10 solution_sm121.cu
// layers a 3xTF32 tensor base GEMM on top for large shapes; this file keeps
// the exact fp32 path for small/odd shapes and for sm_90/sm_100, plus the
// two LoRA GEMM passes (renamed lora_cuda_core_solve; sm121 dispatches).
#include <cuda_runtime.h>

// LoRA scratch (batch x rank) cached grow-on-demand: the bench and
// harness call solve() repeatedly, so a per-call malloc/free pair is pure
// overhead (the round-8 sweep's 13% win here was exactly this).
static float* ll_hidden = nullptr;
static long long ll_hidden_cap = 0;

// LoRA Linear (LeetGPU #85): output = x·Wᵀ + lora_scale·(x·Aᵀ)·Bᵀ
// x (batch, d_in), W (d_out, d_in), A (rank, d_in), B (d_out, rank), fp32.
// Perf: batch=256, d_in=d_out=4096, rank=64.
//
// Design: three register-blocked GEMMs reusing the fp32 batched-matmul
// winner kernel shape (32×32 tiles, 4×4/thread):
//   1. base = x·Wᵀ  (W accessed transposed via index math — no copy)
//   2. hidden = x·Aᵀ (batch×rank, small)
//   3. delta = hidden·Bᵀ (batch×d_out)
// then out = base + lora_scale·delta (fused into kernel 3's epilogue).
#define TILE 32
#define RB 4

// C = alpha·A·Bᵀ + beta·C_in where A(M,K) row-major, B(N,K) row-major
// (i.e. Bᵀ is K×N), C(M,N). Accessing B as Bᵀ: Bᵀ[k][n] = B[n][k].
__global__ void gemm_bt_kernel(const float* A, const float* B, float* C, int M, int N, int K,
                               float alpha, float beta) {
    __shared__ float As[TILE][TILE + 4], Bs[TILE][TILE + 4];   // +4 pad: banks + 16B-safe stores
    int block_m = blockIdx.y * TILE, block_n = blockIdx.x * TILE;
    int tx = threadIdx.x, ty = threadIdx.y;
    float acc[RB][RB];
#pragma unroll
    for (int i = 0; i < RB; i++)
#pragma unroll
        for (int j = 0; j < RB; j++) acc[i][j] = 0.0f;

    int num_tiles = (K + TILE - 1) / TILE;
    // M02: float4 staging when 16B-aligned (K%4==0 && N%4==0 — the K%4 gate
    // covers A rows and B columns, N%4 the B rows); scalar fallback otherwise.
    const bool vec_ok = ((K & 3) == 0) && ((N & 3) == 0);
    const int t4 = TILE / 4;
    const int nth = (TILE / RB) * (TILE / RB);
    for (int t = 0; t < num_tiles; t++) {
        if (vec_ok) {
            const float4* a4 = (const float4*)A;
            const float4* b4 = (const float4*)B;
            for (int idx = tx + ty * (TILE / RB); idx < TILE * t4; idx += nth) {
                int r = idx / t4, f4 = idx % t4;
                // A tile: rows block_m+r, cols t*TILE + f4*4 (row-major)
                int grow = block_m + r, gcol = t * TILE + f4 * 4;
                bool ina = (grow < M) && (gcol + 4 <= K);
                float4 va = ina ? a4[(size_t)grow * (K / 4) + (gcol / 4)]
                                : make_float4(0.f, 0.f, 0.f, 0.f);
                *(float4*)&As[r][f4 * 4] = va;
            }
            // B side needs the transpose-in-smem form: one float4 per (n, k4).
            for (int idx = tx + ty * (TILE / RB); idx < TILE * t4; idx += nth) {
                int n_local = idx / t4, k4 = idx % t4;
                int gn = block_n + n_local, gk = t * TILE + k4 * 4;
                bool inb = (gn < N) && (gk + 4 <= K);
                float4 vb = inb ? b4[(size_t)gn * (K / 4) + (gk / 4)]
                                : make_float4(0.f, 0.f, 0.f, 0.f);
                Bs[k4 * 4 + 0][n_local] = vb.x;
                Bs[k4 * 4 + 1][n_local] = vb.y;
                Bs[k4 * 4 + 2][n_local] = vb.z;
                Bs[k4 * 4 + 3][n_local] = vb.w;
            }
        } else {
#pragma unroll
        for (int i = 0; i < RB; i++) {
            int row = block_m + ty * RB + i, col = t * TILE + tx * RB;
#pragma unroll
            for (int j = 0; j < RB; j++)
                As[ty * RB + i][tx * RB + j] =
                    (row < M && col + j < K) ? A[(size_t)row * K + col + j] : 0.0f;
            // Bs[k_local][n_local] = Bᵀ[t*TILE + k_local][block_n + n_local] = B[n][k]
            int r2 = t * TILE + ty * RB + i;  // k position
            int c2 = block_n + tx * RB;       // n position
#pragma unroll
            for (int j = 0; j < RB; j++)
                Bs[ty * RB + i][tx * RB + j] =
                    (r2 < K && c2 + j < N) ? B[(size_t)(c2 + j) * K + r2] : 0.0f;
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
            if (r < M && c < N) C[(size_t)r * N + c] = alpha * acc[i][j] + beta * C[(size_t)r * N + c];
        }
}

// x, W, A, B, output are device pointers
// CUDA-core fallback entry point (renamed from solve by round 21 so the GB10
// solution_sm121.cu can layer the 3xTF32 tensor base GEMM on top and
// delegate the small shapes and the two LoRA passes here).
static void lora_cuda_core_solve(const float* x, const float* W, const float* A, const float* B,
                      float* output, int batch, int d_in, int d_out, int rank,
                      float lora_scale) {
    // base = x·Wᵀ into output (W == nullptr: base already done by the
    // sm_121 tensor path, run the LoRA passes only)
    if (W != nullptr) {
        dim3 grid((d_out + TILE - 1) / TILE, (batch + TILE - 1) / TILE);
        dim3 block(TILE / RB, TILE / RB);
        gemm_bt_kernel<<<grid, block>>>(x, W, output, batch, d_out, d_in, 1.0f, 0.0f);
        cudaDeviceSynchronize();
    }
    // hidden = x·Aᵀ (batch, rank) — scratch cached grow-on-demand
    long long hid_total = (long long)batch * rank;
    if (ll_hidden_cap < hid_total) {
        if (ll_hidden) cudaFree(ll_hidden);
        cudaMalloc(&ll_hidden, (size_t)hid_total * sizeof(float));
        ll_hidden_cap = hid_total;
    }
    {
        dim3 grid((rank + TILE - 1) / TILE, (batch + TILE - 1) / TILE);
        dim3 block(TILE / RB, TILE / RB);
        gemm_bt_kernel<<<grid, block>>>(x, A, ll_hidden, batch, rank, d_in, 1.0f, 0.0f);
        cudaDeviceSynchronize();
    }
    // output += lora_scale · hidden·Bᵀ
    {
        dim3 grid((d_out + TILE - 1) / TILE, (batch + TILE - 1) / TILE);
        dim3 block(TILE / RB, TILE / RB);
        gemm_bt_kernel<<<grid, block>>>(ll_hidden, B, output, batch, d_out, rank, lora_scale, 1.0f);
        cudaDeviceSynchronize();
    }
}
