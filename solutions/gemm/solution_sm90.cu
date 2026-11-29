// GEMM (LeetGPU #22, medium) — H100/H200 (sm_90) variant.
//
// Tensor-core path with Hopper-scale resources:
//   mma.sync.aligned.m16n8k16 f32.f16.f16.f32 (warp-level tensor cores;
//   note: wgmma.mma_async is NOT compilable on this toolchain — CUDA 13.0
//   ptxas removed the sm_90a target, verified 2026-11-29: "Instruction
//   'wgmma.commit_group' not supported on .target 'sm_90'"). mma.sync IS
//   the supported tensor-core instruction on sm_90 under CUDA 13.
//   128x128 block tile (smem 228 KB/SM on Hopper vs 99 KB/block on GB10),
//   64x8 thread micro-tile = 16x16 accum registers per thread, K streamed
//   through a double-buffered cp.async pipeline (cp.async.cg 16B, 2 stages).
// C = alpha*A*B + beta*C; A(M,K) fp16 row-major, B(K,N) fp16 row-major,
// C(M,N) fp16, fp32 accumulation.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define BM 128
#define BN 128
#define BK 16

// stage: A tile BM x BK + B tile BK x BN in half
#define SMEM_BYTES ((BM * BK + BK * BN) * 2 * 2)   // x2 for double buffer

// cp.async 16B
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}


// mma.sync m16n8k16: A row-major 16x16 fragment: 8 regs (4 x 32b pairs);
// B col-major 16x8: 2 regs; D/C 4 floats.
// Warp computes a 16x8 slice; a 128x128 tile = 8x16 warp slices = 128 warps...
// -> one warp per 32x32 sub-tile via 2x2 mma calls? Keep it simple and
// correct: each warp computes a 32x64 output chunk with 2x8 = 16 mma tiles.
__global__ void __launch_bounds__(256)
gemm_mma_kernel(const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C,
                int M, int N, int K, float alpha, float beta) {
    extern __shared__ half sm[];
    half* sA[2] = { sm, sm + BM * BK };
    half* sB[2] = { sm + 2 * BM * BK, sm + 2 * BM * BK + BK * BN };

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warps_per_row = BN / 64;         // 2 warps across for 128-wide tile
    const int wr = warp / warps_per_row;       // warp row group
    const int wc = warp % warps_per_row;

    // each warp owns a 64x64 chunk of the 128x128 tile (4 warps, each 64x64)
    const int w_row0 = wr * 64;
    const int w_col0 = wc * 64;

    // per-lane accumulators: 64x64 chunk = 4x8 mma tiles of 16x8 = 32 acc floats/lane
    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) acc[i] = 0.0f;

    // mma fragment register indices (m16n8k16 row.col):
    // A regs: a0 = A[row_group + lane/4][k*2 + lane%2 ...] — standard layout
    // We load fragments from smem per mma step.

    int stage = 0;
    // prologue: stage 0
    {
        for (int idx = tid * 8; idx < BM * BK; idx += 256 * 8) {
            int r = idx / BK, c = idx % BK;
            *(uint4*)(sA[0] + r * BK + c) = *(const uint4*)(A + (size_t)(blockIdx.y * BM + r) * K + c);
        }
        for (int idx = tid * 8; idx < BK * BN; idx += 256 * 8) {
            int r = idx / BN, c = idx % BN;
            *(uint4*)(sB[0] + r * BN + c) = *(const uint4*)(B + (size_t)r * N + blockIdx.x * BN + c);
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
        __syncthreads();
    }

    for (int k0 = 0; k0 < K; k0 += BK) {
        int nxt = stage ^ 1;
        bool prefetched = (k0 + BK < K);
        if (prefetched) {
            int go = k0 + BK;
            for (int idx = tid * 8; idx < BM * BK; idx += 256 * 8) {
                int r = idx / BK, c = idx % BK;
                cp_async16(sA[nxt] + r * BK + c,
                           A + (size_t)(blockIdx.y * BM + r) * K + go + c);
            }
            for (int idx = tid * 8; idx < BK * BN; idx += 256 * 8) {
                int r = idx / BN, c = idx % BN;
                cp_async16(sB[nxt] + r * BN + c,
                           B + (size_t)(go + r) * N + blockIdx.x * BN + c);
            }
            asm volatile("cp.async.commit_group;\n");
        }
        // stage `stage` was loaded earlier; the only group allowed in flight is the
        // one just issued for `nxt` (consumed next iteration). On the last iteration
        // nothing was issued -> drain all. MUST precede the fragment loads below.
        if (prefetched)
            asm volatile("cp.async.wait_group 1;\n");
        else
            asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        // 4x8 mma tiles: 16-row x 8-col each covering 64x64
        #pragma unroll
        for (int mi = 0; mi < 4; mi++) {
            #pragma unroll
            for (int ni = 0; ni < 8; ni++) {
                // load A fragment (16x16 from rows w_row0+mi*16, k cols)
                unsigned a0, a1, a2, a3;
                {
                    int r0 = w_row0 + mi * 16 + (lane >> 2);
                    int c0 = (lane & 3) * 2;
                    const half* pa = sA[stage] + r0 * BK + c0;
                    a0 = *(const unsigned*)(pa);
                    a1 = *(const unsigned*)(pa + 8 * BK);
                    a2 = *(const unsigned*)(pa + 8);
                    a3 = *(const unsigned*)(pa + 8 * BK + 8);
                }
                // load B fragment (16x8 col-major view from sB: B[k][n])
                unsigned b0, b1;
                {
                    int n0c = w_col0 + ni * 8 + (lane & 3) * 2;
                    int k0c = lane >> 2;
                    const half* pb = sB[stage] + k0c * BN + n0c;
                    b0 = *(const unsigned*)(pb);
                    b1 = *(const unsigned*)(pb + 8 * BN);
                }
                float* d = acc + (mi * 8 + ni) * 4;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        stage = nxt;
        __syncthreads();
    }

    // epilogue
    #pragma unroll
    for (int mi = 0; mi < 4; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 8; ni++) {
            const float* d = acc + (mi * 8 + ni) * 4;
            // m16n8 fragment: lane l holds rows (l>>2)+{0,8}, cols (l&3)*2+{0,1}
            int r0 = blockIdx.y * BM + w_row0 + mi * 16 + (lane >> 2);
            int c0 = blockIdx.x * BN + w_col0 + ni * 8 + (lane & 3) * 2;
            int rows[2] = { r0, r0 + 8 };
            #pragma unroll
            for (int ri = 0; ri < 2; ri++) {
                int gm = rows[ri];
                if (gm < M) {
                    if (c0 < N)
                        C[(size_t)gm * N + c0] = __float2half(alpha * d[ri * 2] + beta * __half2float(C[(size_t)gm * N + c0]));
                    if (c0 + 1 < N)
                        C[(size_t)gm * N + c0 + 1] = __float2half(alpha * d[ri * 2 + 1] + beta * __half2float(C[(size_t)gm * N + c0 + 1]));
                }
            }
        }
    }
}

// A, B, C are device pointers
extern "C" void solve(const half* A, const half* B, half* C, int M, int N, int K, float alpha,
                      float beta) {
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    cudaFuncSetAttribute(gemm_mma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    gemm_mma_kernel<<<grid, 256, SMEM_BYTES>>>(A, B, C, M, N, K, alpha, beta);
    cudaDeviceSynchronize();
}
