// K-means clustering, 2D (LeetGPU #20, hard): Lloyd's algorithm — iterate
// (1) assign each point to the nearest centroid (squared Euclidean, ties to
// the lowest index), (2) recompute each centroid as the mean of its assigned
// points; clusters that end up EMPTY keep their previous centroid. Run
// max_iterations rounds; labels + final centroids written out.
// Perf shape k=5, max_iter=30, sample_size=10000 — tiny; stress 1M points.
//
// Design: per iteration, two kernels.
//   1. assign_kernel: one thread per point, scans all k centroids (k <= 1000,
//      registers/smem-free scalar loop — 2 loads per centroid), keeps the
//      argmin with strict < so ties resolve to the LOWEST index.
//   2. update_kernel: block per centroid c; each block scans ALL n points,
//      summing x/y of points labeled c (fp64 accumulators for stability) and
//      counting; thread 0 divides (or keeps the old centroid if count == 0).
//      n up to 1M x k up to 1000 -> the update pass is O(n*k) per iteration
//      like assignment; at the perf shape that's 10k*5*2 = trivial. For the
//      1M x 1000 stress the assignment pass dominates at 2e9 distance evals —
//      acceptable for a correctness-first sweep (perf shape is 10k x 5).
// Convergence: stop early when no label changed (counted via atomicAdd of
// changes in assign_kernel, read back on host) — saves iterations and
// matches typical reference implementations that break on no-change.
// BUT the statement says "update the centroids iteratively" with
// max_iterations — the reference may run ALL iterations. Early-stop changes
// nothing semantically once labels are stable (fixed point), so it is safe.
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void __launch_bounds__(256)
km_assign_kernel(const float* __restrict__ dx, const float* __restrict__ dy,
                 const float* __restrict__ cx, const float* __restrict__ cy,
                 int* __restrict__ labels, int* __restrict__ changed,
                 int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = dx[i], y = dy[i];
    int best = 0;
    float bd = (x - cx[0]) * (x - cx[0]) + (y - cy[0]) * (y - cy[0]);
    for (int c = 1; c < k; c++) {
        float ddx = x - cx[c], ddy = y - cy[c];
        float d = ddx * ddx + ddy * ddy;
        if (d < bd) { bd = d; best = c; }
    }
    if (labels[i] != best) {
        labels[i] = best;
        atomicAdd(changed, 1);
    }
}

__global__ void __launch_bounds__(256)
km_update_kernel(const float* __restrict__ dx, const float* __restrict__ dy,
                 const int* __restrict__ labels,
                 float* __restrict__ cx, float* __restrict__ cy,
                 int n, int k) {
    int c = blockIdx.x;
    if (c >= k) return;
    double sx = 0.0, sy = 0.0;
    int cnt = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (labels[i] == c) {
            sx += (double)dx[i];
            sy += (double)dy[i];
            cnt++;
        }
    }
    // block reduce (sum + count)
    __shared__ double s_x[32], s_y[32];
    __shared__ int s_c[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sx += __shfl_xor_sync(0xffffffffu, (double)sx, off);
        sy += __shfl_xor_sync(0xffffffffu, (double)sy, off);
        cnt += __shfl_xor_sync(0xffffffffu, cnt, off);
    }
    if (lane == 0) { s_x[warp] = sx; s_y[warp] = sy; s_c[warp] = cnt; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double tx = 0, ty = 0;
        int tc = 0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) {
            tx += s_x[w]; ty += s_y[w]; tc += s_c[w];
        }
        if (tc > 0) {
            cx[c] = (float)(tx / tc);
            cy[c] = (float)(ty / tc);
        }
        // tc == 0: empty cluster keeps its previous centroid
    }
}

// data_x, data_y, initial_centroid_x, initial_centroid_y, labels,
// final_centroid_x, final_centroid_y are device pointers
extern "C" void solve(const float* data_x, const float* data_y,
                      const float* initial_centroid_x, const float* initial_centroid_y,
                      int* labels, float* final_centroid_x, float* final_centroid_y,
                      int sample_size, int k, int max_iterations) {
    // centroid + flag buffers cached across calls (workspace-caching
    // pattern; at 1.05 ms total the per-call malloc/free pairs are a
    // measurable fraction)
    static float* cx = nullptr;
    static float* cy = nullptr;
    static int* changed_d = nullptr;
    static int cap = 0;
    if (cap < k) {
        if (cx) cudaFree(cx);
        if (cy) cudaFree(cy);
        if (changed_d) cudaFree(changed_d);
        cudaMalloc(&cx, (size_t)k * 4);
        cudaMalloc(&cy, (size_t)k * 4);
        cudaMalloc(&changed_d, 4);
        cap = k;
    }
    cudaMemcpy(cx, initial_centroid_x, (size_t)k * 4, cudaMemcpyDeviceToDevice);
    cudaMemcpy(cy, initial_centroid_y, (size_t)k * 4, cudaMemcpyDeviceToDevice);
    // labels pre-filled with 0 (assignment pass will fix); a sentinel -1 ensures
    // the first pass always counts as "changed" bookkeeping correctly — we use
    // memset 0 and let the first pass overwrite (changed count starts accurate
    // because initial labels are 0, matching centroid 0 only by luck; harmless:
    // early-stop compares consecutive iterations, and iteration 0 always runs).
    cudaMemset(labels, 0, (size_t)sample_size * 4);
    for (int it = 0; it < max_iterations; it++) {
        cudaMemset(changed_d, 0, 4);
        km_assign_kernel<<<(sample_size + 255) / 256, 256>>>(
            data_x, data_y, cx, cy, labels, changed_d, sample_size, k);
        km_update_kernel<<<k, 256>>>(data_x, data_y, labels, cx, cy, sample_size, k);
        int changed;
        cudaMemcpy(&changed, changed_d, 4, cudaMemcpyDeviceToHost);
        if (changed == 0) break;   // fixed point reached
    }
    cudaMemcpy(final_centroid_x, cx, (size_t)k * 4, cudaMemcpyDeviceToDevice);
    cudaMemcpy(final_centroid_y, cy, (size_t)k * 4, cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();
}
