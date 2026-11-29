// All-pairs shortest paths via Floyd-Warshall (LeetGPU #73, hard): N x N
// row-major distance matrix, +inf = no edge, diagonal 0, no negative cycles.
// For k = 0..N-1 in ORDER: d[i][j] = min(d[i][j], d[i][k] + d[k][j]).
// Perf shape N=2048 (2048 sequential dependent k-steps, each a full-matrix
// min-plus relaxation — 8.6 G min-plus ops total, DRAM-bound per step).
//
// Design: one kernel launch per k (2048 launches, stream-serialized — the k
// loop is inherently sequential since step k+1 reads step k's output). Each
// launch is a 2D grid over (i, j); the row d[i][k] and column d[k][j] are
// broadcast-read (L2-cache friendly: row i reads d[i][k] once per block, the
// k-row d[k][*] is read by every block and stays hot in L2).
//
// The classic pitfall — reading d[i][k] and d[k][j] while other blocks write
// d[i][j] in the same launch — is safe here BY CONSTRUCTION of FW: within one
// k-step, only cell (i,j) reads cells (i,k) and (k,j), and cells (i,k)/(k,j)
// are not modified during step k (row k: d[k][k] = 0 so d[k][j] relaxes to
// min(d[k][j], d[k][k] + d[k][j]) = d[k][j] — unchanged; same for column k).
// So no cross-block write/read hazard exists within a launch, and __syncthreads
// between launches (implicit in kernel boundaries) orders the k steps.
//
// +inf semantics: inf + x = inf (IEEE), min(inf, inf) = inf — the min-plus
// algebra works with raw float inf as long as we never produce NaN
// (inf - inf never occurs; only additions of non-negative... actually weights
// may be negative per the "no negative cycles" constraint, but inf + finite
// = inf always, so no NaN path).
#include <cuda_runtime.h>

#define APSP_TILE 16

// one k-step: grid-stride over all (i, j)
__global__ void __launch_bounds__(256)
apsp_relax_kernel(float* __restrict__ d, int N, int k) {
    // 2D tile mapping: each block covers 16x16 cells; threads 1D-stride inside
    const int tj = blockIdx.x * APSP_TILE;
    const int ti = blockIdx.y * APSP_TILE;
    const int tid = threadIdx.x;
    // each thread handles a strided set of cells within the tile
    for (int idx = tid; idx < APSP_TILE * APSP_TILE; idx += blockDim.x) {
        int r = idx / APSP_TILE, c = idx - r * APSP_TILE;
        int i = ti + r, j = tj + c;
        if (i < N && j < N) {
            float dikj = d[(size_t)i * N + k] + d[(size_t)k * N + j];
            float old = d[(size_t)i * N + j];
            if (dikj < old) d[(size_t)i * N + j] = dikj;
        }
    }
}

// dist and output are device pointers
extern "C" void solve(const float* dist, float* output, int N) {
    if (dist != output) {
        cudaMemcpy(output, dist, (size_t)N * N * 4, cudaMemcpyDeviceToDevice);
    }
    dim3 tblk(256);
    dim3 grid((N + APSP_TILE - 1) / APSP_TILE, (N + APSP_TILE - 1) / APSP_TILE);
    for (int k = 0; k < N; k++) {
        apsp_relax_kernel<<<grid, tblk>>>(output, N, k);
    }
    cudaDeviceSynchronize();
}
