// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>
#include <vector>

// Grouped GEMM (LeetGPU #99, MoE-style): for each group g with rows
// [offsets[g], offsets[g+1]): C[start:end] = A[start:end] @ B[g].
// A (M_total, K), B (G, K, N), C (M_total, N), offsets (G+1) int32.
// Groups may be empty; every row belongs to exactly one group. tol 1e-4.
// Perf: G=8, M_total=8192, K=1024, N=2048 (34.4 GFLOP).
//
// Design: register-blocked GEMM (the pattern from solutions/gemm — 64x64
// tiles, 4x4 per thread, k streamed in 16-float smem chunks) with a host-
// built tile schedule: offsets are copied to host (G+1 ints), each group
// contributes ceil(Mg/64) tiles, and a small (tile -> (g, m_base)) array
// is uploaded so each block resolves its group with one load.
#define TILE 64
#define RB 4
#define KD 16

// The actual kernel used: same as above but with the mend guard resolved.
__global__ void grouped_gemm2_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                     const int* __restrict__ sched, float* __restrict__ C, int K,
                                     int N) {
    __shared__ float As[TILE][TILE + 4];   // +4 pad: bank conflicts + 16B-safe float4 stores
    __shared__ float Bs[TILE][TILE + 4];
    int g = sched[blockIdx.x * 3];
    int m0 = sched[blockIdx.x * 3 + 1];
    int mend = sched[blockIdx.x * 3 + 2];

    int ty = threadIdx.y;
    int tx = threadIdx.x;
    int row0 = m0 + ty * RB;
    int col0 = blockIdx.y * TILE + tx * RB;

    const float* Ag = A;
    const float* Bg = B + (size_t)g * K * N;

    float acc[RB][RB];
    for (int i = 0; i < RB; i++)
        for (int j = 0; j < RB; j++) acc[i][j] = 0.0f;

    int num_k = (K + TILE - 1) / TILE;
    // M02: float4 staging when the slice is 16B-aligned (K%4==0, N%4==0);
    // scalar fallback otherwise.
    const bool vec_ok = ((K & 3) == 0) && ((N & 3) == 0);
    const int t4 = TILE / 4;
    const int nth = blockDim.x * blockDim.y;
    for (int t = 0; t < num_k; t++) {
        int kbase = t * TILE;
        if (vec_ok) {
            const float4* a4 = (const float4*)Ag;
            const float4* b4 = (const float4*)Bg;
            const int col_base = blockIdx.y * TILE;   // block-level column base
            const int row_base = m0;                  // block-level row base
            for (int idx = tx + ty * blockDim.x; idx < TILE * t4; idx += nth) {
                int r = idx / t4, f4 = idx % t4;
                int gr = row_base + r, gc = kbase + f4 * 4;
                bool in = (gr < mend) && (gc + 4 <= K);
                float4 v = in ? a4[(size_t)gr * (K / 4) + (gc / 4)]
                              : make_float4(0.f, 0.f, 0.f, 0.f);
                *(float4*)&As[r][f4 * 4] = v;
                int gr2 = kbase + r, gc2 = col_base + f4 * 4;
                bool in2 = (gr2 < K) && (gc2 + 4 <= N);
                float4 v2 = in2 ? b4[(size_t)gr2 * (N / 4) + (gc2 / 4)]
                                : make_float4(0.f, 0.f, 0.f, 0.f);
                *(float4*)&Bs[r][f4 * 4] = v2;
            }
        } else {
        for (int i = 0; i < RB; i++) {
            int r = row0 + i;
            for (int j = 0; j < RB; j++) {
                int c = kbase + tx * RB + j;
                As[ty * RB + i][tx * RB + j] = (r < mend && c < K) ? Ag[(size_t)r * K + c] : 0.0f;
            }
        }
        for (int i = 0; i < RB; i++) {
            int r2 = kbase + ty * RB + i;
            for (int j = 0; j < RB; j++) {
                int c2 = col0 + j;
                Bs[ty * RB + i][tx * RB + j] =
                    (r2 < K && c2 < N) ? Bg[(size_t)r2 * N + c2] : 0.0f;
            }
        }
        }
        __syncthreads();
        for (int kk = 0; kk < TILE; kk++) {
            float ar[RB], br[RB];
            for (int i = 0; i < RB; i++) ar[i] = As[ty * RB + i][kk];
            for (int j = 0; j < RB; j++) br[j] = Bs[kk][tx * RB + j];
            for (int i = 0; i < RB; i++)
                for (int j = 0; j < RB; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < RB; i++) {
        int r = row0 + i;
        if (r >= mend) continue;
        for (int j = 0; j < RB; j++) {
            int c = col0 + j;
            if (c < N) C[(size_t)r * N + c] = acc[i][j];
        }
    }
}

// Host tile schedule, shared by both dispatch paths: each entry is
// (g, m0, mend) — one BM-row tile of group g starting at m0 with the
// group's exclusive end as the row guard. Returns the device copy in
// *d_sched_p / *ntiles_p; the CALLER frees d_sched. The D2H offsets
// read is task-required (the schedule is data-dependent).
static void grouped_gemm_build_sched(const int* group_offsets, int G, int M_total, int BM,
                                    int** d_sched_p, int* ntiles_p) {
    std::vector<int> h_off(G + 1);
    cudaMemcpy(h_off.data(), group_offsets, (G + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    std::vector<int> sched;
    sched.reserve(G * 3 * ((M_total + BM - 1) / BM));
    int ntiles = 0;
    for (int g = 0; g < G; g++) {
        int start = h_off[g], end = h_off[g + 1];
        for (int m0 = start; m0 < end; m0 += BM) {
            sched.push_back(g);
            sched.push_back(m0);
            sched.push_back(end);
            ntiles++;
        }
    }
    int* d_sched;
    cudaMalloc(&d_sched, sched.size() * sizeof(int));
    cudaMemcpy(d_sched, sched.data(), sched.size() * sizeof(int), cudaMemcpyHostToDevice);
    *d_sched_p = d_sched;
    *ntiles_p = ntiles;
}

// A, B, group_offsets, C are device pointers.
// CUDA-core fallback entry point (renamed from solve by round 21 so the GB10
// solution_sm121.cu can layer the 3xTF32 tensor path on top and delegate the
// small/odd shapes here). sm_90/sm_100 use this directly.
static void grouped_gemm_cuda_core_solve(const float* A, const float* B, const int* group_offsets,
                                        float* C, int G, int M_total, int K, int N) {
    int* d_sched;
    int ntiles;
    grouped_gemm_build_sched(group_offsets, G, M_total, TILE, &d_sched, &ntiles);
    dim3 grid(ntiles > 0 ? ntiles : 1, (N + TILE - 1) / TILE);
    dim3 block(TILE / RB, TILE / RB);
    grouped_gemm2_kernel<<<grid, block>>>(A, B, d_sched, C, K, N);
    cudaDeviceSynchronize();
    cudaFree(d_sched);
}
