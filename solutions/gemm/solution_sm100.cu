// GEMM (LeetGPU #22, medium) — B200 (sm_100) variant.
//
// Tensor-core path with Blackwell-DC resources:
//   mma.sync.aligned.m16n8k16 f32.f16.f16.f32 warp-level tensor cores.
//   NOTE: tcgen05.mma is NOT compilable on this toolchain — CUDA 13.0 ptxas
//   removed the sm_100a target (verified 2026-11-29: "Instruction
//   'tcgen05.alloc' not supported on .target 'sm_100'"). mma.sync IS the
//   supported tensor-core instruction on sm_100 under CUDA 13.
//   TMA-style loads: cp.async.bulk 1-D bulk copies with mbarrier completion
//   (compiles and runs on sm_100; the tensor-map 5-D TMA descriptor API is
//   host-side and needs cuTensorMapEncodeTiled — the 1-D bulk path covers
//   the row-major staging here). 128x128 tile, mbarrier producer/consumer
//   ring, fp32 accumulation, beta read-modify-write epilogue.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define BM 128
#define BN 128
#define BK 32

#define STAGES 2
#define SMEM_BYTES (STAGES * (BM * BK + BK * BN) * 2 + 8)

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return (unsigned)__cvta_generic_to_shared(p);
}

__global__ void __launch_bounds__(256)
gemm_mma100_kernel(const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C,
                   int M, int N, int K, float alpha, float beta) {
    extern __shared__ half sm[];
    __shared__ unsigned long long mbar[STAGES];
    half* sA = sm;                          // [STAGES][BM*BK]
    half* sB = sm + STAGES * BM * BK;       // [STAGES][BK*BN]

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warps_per_row = 2;
    const int wr = warp / warps_per_row;
    const int wc = warp % warps_per_row;
    const int w_row0 = wr * 64;
    const int w_col0 = wc * 64;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 256;\n" :: "r"(smem_u32(&mbar[s])));
    }
    __syncthreads();

    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) acc[i] = 0.0f;

    const int cta = blockIdx.y * gridDim.x + blockIdx.x;
    (void)cta;

    auto load_stage = [&](int s, int k0) {
        // A tile: BM rows x BK cols, contiguous in K (row-major) — one bulk copy
        // per row would be BK*2 bytes; instead bulk the whole 2D tile as
        // BM separate 1-D copies (async, mbarrier-tracked)
        if (tid == 0) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                         :: "r"(smem_u32(&mbar[s])), "n"((BM * BK + BK * BN) * 2) : "memory");
            const half* Ag = A + (size_t)blockIdx.y * BM * K + k0;
            const half* Bg = B + (size_t)k0 * N + blockIdx.x * BN;
            #pragma unroll
            for (int r = 0; r < BM; r++)
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                             :: "r"(smem_u32(sA + s * BM * BK + r * BK)),
                                "l"(Ag + r * (size_t)K), "n"(BK * 2),
                                "r"(smem_u32(&mbar[s])) : "memory");
            #pragma unroll
            for (int r = 0; r < BK; r++)
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                             :: "r"(smem_u32(sB + s * BK * BN + r * BN)),
                                "l"(Bg + r * (size_t)N), "n"(BN * 2),
                                "r"(smem_u32(&mbar[s])) : "memory");
        }
    };

    // prologue
    load_stage(0, 0);
    asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group 0;\n" ::: "memory");
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {
        int s = (k0 / BK) % STAGES;
        bool prefetched = (k0 + BK < K);
        if (prefetched) load_stage((s + 1) % STAGES, k0 + BK);
        // wait for stage s's loads (issued earlier) while leaving the just-issued
        // prefetch in flight; on the last iteration drain everything. Must precede
        // the fragment loads.
        if (prefetched)
            asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group 1;\n" ::: "memory");
        else
            asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group 0;\n" ::: "memory");
        __syncthreads();

        #pragma unroll
        for (int mi = 0; mi < 4; mi++) {
            #pragma unroll
            for (int ni = 0; ni < 8; ni++) {
                unsigned a0, a1, a2, a3, b0, b1;
                {
                    int r0 = w_row0 + mi * 16 + (lane >> 2);
                    int c0 = (lane & 3) * 2;
                    const half* pa = sA + s * BM * BK + r0 * BK + c0;
                    a0 = *(const unsigned*)(pa);
                    a1 = *(const unsigned*)(pa + 8 * BK);
                    a2 = *(const unsigned*)(pa + 8);
                    a3 = *(const unsigned*)(pa + 8 * BK + 8);
                }
                {
                    int n0c = w_col0 + ni * 8 + (lane & 3) * 2;
                    int k0c = lane >> 2;
                    const half* pb = sB + s * BK * BN + k0c * BN + n0c;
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
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 4; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 8; ni++) {
            const float* d = acc + (mi * 8 + ni) * 4;
            int r0 = blockIdx.y * BM + w_row0 + mi * 16 + (lane >> 2);
            int c0 = blockIdx.x * BN + w_col0 + ni * 8 + (lane & 3) * 2;
            #pragma unroll
            for (int ri = 0; ri < 2; ri++) {
                int gm = r0 + ri * 8;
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
    cudaFuncSetAttribute(gemm_mma100_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         SMEM_BYTES);
    gemm_mma100_kernel<<<grid, 256, SMEM_BYTES>>>(A, B, C, M, N, K, alpha, beta);
    cudaDeviceSynchronize();
}
