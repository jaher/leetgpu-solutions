// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Nearest neighbor (LeetGPU #38): for each of N 3D points, the index j≠i of
// the closest point (exact argmin of squared distance; ties → lowest index,
// matching torch.argmin). N=10000 (perf), coordinates [-1000, 1000].
//
// Design: one thread per query point i; scan all j, keep the min dist² and
// its index. O(N²) = 100M distance evals for the perf shape — each thread
// reads 3 floats per candidate (12 B), coalesced across j within a thread
// only if threads iterate j in the same order... they do: thread i, loop j.
// At a given loop iteration j, threads i..i+31 read points[j] — the SAME
// address (broadcast). The points[i] register values stay hot. So the
// working set streams once; L2 serves the broadcast.
__global__ void nn_kernel(const float* points, int* indices, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float xi = points[3 * i], yi = points[3 * i + 1], zi = points[3 * i + 2];
    float best = INFINITY;
    int best_j = 0;
    for (int j = 0; j < N; j++) {
        if (j == i) continue;
        float dx = points[3 * j] - xi;
        float dy = points[3 * j + 1] - yi;
        float dz = points[3 * j + 2] - zi;
        float d = dx * dx + dy * dy + dz * dz;
        if (d < best) {
            best = d;
            best_j = j;
        }
    }
    indices[i] = best_j;
}

// points, indices are device pointers
extern "C" void solve(const float* points, int* indices, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    nn_kernel<<<blocks, threads>>>(points, indices, N);
    cudaDeviceSynchronize();
}
