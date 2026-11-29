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
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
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
    for (int t = 0; t < num_k; t++) {
        int kbase = t * TILE;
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

// A, B, group_offsets, C are device pointers
extern "C" void solve(const float* A, const float* B, const int* group_offsets, float* C, int G,
                      int M_total, int K, int N) {
    // copy offsets to host and build the tile schedule
    std::vector<int> h_off(G + 1);
    cudaMemcpy(h_off.data(), group_offsets, (G + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    std::vector<int> sched;
    sched.reserve(G * 3 * ((M_total + TILE - 1) / TILE));
    int ntiles = 0;
    for (int g = 0; g < G; g++) {
        int start = h_off[g], end = h_off[g + 1];
        for (int m0 = start; m0 < end; m0 += TILE) {
            sched.push_back(g);
            sched.push_back(m0);
            sched.push_back(end);
            ntiles++;
        }
    }
    int* d_sched;
    cudaMalloc(&d_sched, sched.size() * sizeof(int));
    cudaMemcpy(d_sched, sched.data(), sched.size() * sizeof(int), cudaMemcpyHostToDevice);
    dim3 grid(ntiles > 0 ? ntiles : 1, (N + TILE - 1) / TILE);
    dim3 block(TILE / RB, TILE / RB);
    grouped_gemm2_kernel<<<grid, block>>>(A, B, d_sched, C, K, N);
    cudaDeviceSynchronize();
    cudaFree(d_sched);
}
