// BFS shortest path on an unweighted 2D grid (LeetGPU #46, hard): 4-direction
// moves, 0 = free, 1 = obstacle, return the shortest path length or -1.
// Start/end guaranteed free and in bounds; start == end returns 0.
// Perf shape 500x500 = 250k cells.
//
// Design: level-synchronous BFS with a compacted frontier — the standard
// GPU formulation:
//   dist[] init: -1 everywhere; dist[start] = 0.
//   per level: expand_kernel takes the frontier list (cell indices); each
//   thread examines the 4 neighbors; a neighbor that is free with
//   dist == -1 is claimed via atomicCAS(-1 -> level+1) and appended to the
//   next frontier by atomicAdd ticket. Append order is nondeterministic —
//   irrelevant: every cell appended at a level has exactly that dist.
//   Host loop: while frontier non-empty and end unreached: swap, level++.
// Claim-before-append guarantees one parent per cell (no duplicate entries),
// so frontier sizes are bounded by the number of cells and each cell enters
// the frontier exactly once — O(cells) total work, O(diameter) launches.
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void bfs_expand_kernel(const int* __restrict__ grid,
                                  int* __restrict__ dist,
                                  const int* __restrict__ frontier,
                                  int* __restrict__ next_frontier,
                                  int* __restrict__ next_count,
                                  int frontier_count, int rows, int cols,
                                  int level) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= frontier_count) return;
    int cell = frontier[idx];
    int r = cell / cols, c = cell - r * cols;
    int dnext = level + 1;
    // 4 neighbors
    #pragma unroll
    for (int e = 0; e < 4; e++) {
        int nr = r + (e == 0) - (e == 1);
        int nc = c + (e == 2) - (e == 3);
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
        int ncell = nr * cols + nc;
        if (grid[ncell] != 0) continue;
        if (atomicCAS(&dist[ncell], -1, dnext) == -1) {
            int slot = atomicAdd(next_count, 1);
            next_frontier[slot] = ncell;
        }
    }
}

// grid, rows, cols, start/end — returns path length or -1 (host return value)
extern "C" int solve(const int* grid, int rows, int cols,
                     int start_row, int start_col,
                     int end_row, int end_col) {
    int ncells = rows * cols;
    int *dist, *frontier, *next_frontier, *next_count;
    cudaMalloc(&dist, (size_t)ncells * 4);
    cudaMalloc(&frontier, (size_t)ncells * 4);
    cudaMalloc(&next_frontier, (size_t)ncells * 4);
    cudaMalloc(&next_count, 4);
    // dist init -1
    cudaMemset(dist, 0xFF, (size_t)ncells * 4);   // -1 in two's complement
    int start = start_row * cols + start_col;
    int end = end_row * cols + end_col;
    int h_count = 1;
    cudaMemcpy(frontier, &start, 4, cudaMemcpyHostToDevice);
    int zero = 0;
    cudaMemcpy(dist + start, &zero, 4, cudaMemcpyHostToDevice);   // dist[start] = 0
    int level = 0;
    bool reached = (start == end);
    while (!reached && h_count > 0) {
        cudaMemcpy(next_count, &zero, 4, cudaMemcpyHostToDevice);
        bfs_expand_kernel<<<(h_count + 255) / 256, 256>>>(
            grid, dist, frontier, next_frontier, next_count, h_count, rows, cols, level);
        cudaMemcpy(&h_count, next_count, 4, cudaMemcpyDeviceToHost);
        // swap frontiers
        int* t = frontier; frontier = next_frontier; next_frontier = t;
        level++;
        int dd;
        cudaMemcpy(&dd, dist + end, 4, cudaMemcpyDeviceToHost);
        if (dd != -1) reached = true;
    }
    int result = -1;
    if (reached) {
        cudaMemcpy(&result, dist + end, 4, cudaMemcpyDeviceToHost);
    }
    cudaDeviceSynchronize();
    cudaFree(dist); cudaFree(frontier); cudaFree(next_frontier); cudaFree(next_count);
    return result;
}
