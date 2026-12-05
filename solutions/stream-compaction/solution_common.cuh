// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Stream compaction (LeetGPU #72): keep elements > 0, order-preserving,
// into out (pre-zeroed; only out[:k] written by the reference). Exact.
//
// Design v3 (after the multi-level chunk scan proved error-prone — see
// transcript): fixed-width block spans.
//   - At most 512 blocks; block b owns the contiguous span
//     [b*span, min((b+1)*span, N)), span = ceil(N/512).
//   - Kernel 1 (local scan): each block walks its span in 512-wide shared
//     memory passes (Blelloch), writing the local exclusive scan to `pos`
//     and its span total to `totals[b]`.
//   - Kernel 2 (scan_small): one block scans the <=512 totals INCLUSIVELY
//     (offset for span b = totals[b-1]).
//   - Kernel 3 (scatter): re-walk; for each kept element,
//     out[pos[i] + offset[b]] = A[i].
#define BLOCK 256

__global__ void local_scan_kernel(const float* A, int* pos, int* totals, int N, int span) {
    __shared__ int temp[512];
    __shared__ int block_total;
    int base = blockIdx.x * span;
    int end = min(base + span, N);
    int tid = threadIdx.x;
    if (tid == 0) block_total = 0;
    __syncthreads();

    __shared__ int s_running;  // exclusive offset within the span (shared:
    // every thread must see the running total, not just thread 0)
    if (tid == 0) s_running = 0;
    __syncthreads();
    for (int start = base; start < end; start += 512) {
        int a = (start + 2 * tid < end) ? (A[start + 2 * tid] > 0.0f) : 0;
        int b = (start + 2 * tid + 1 < end) ? (A[start + 2 * tid + 1] > 0.0f) : 0;
        temp[2 * tid] = a;
        temp[2 * tid + 1] = b;
        __syncthreads();
        int offset = 1;
        for (int d = 256; d > 0; d >>= 1) {
            __syncthreads();
            if (tid < d) {
                int ai = offset * (2 * tid + 1) - 1;
                int bi = offset * (2 * tid + 2) - 1;
                temp[bi] += temp[ai];
            }
            offset *= 2;
        }
        __syncthreads();
        if (tid == 0) {
            block_total += temp[511];
            temp[511] = 0;
        }
        for (int d = 1; d < 512; d *= 2) {
            offset >>= 1;
            __syncthreads();
            if (tid < d) {
                int ai = offset * (2 * tid + 1) - 1;
                int bi = offset * (2 * tid + 2) - 1;
                int t = temp[ai];
                temp[ai] = temp[bi];
                temp[bi] += t;
            }
        }
        __syncthreads();
        int running = s_running;
        if (start + 2 * tid < end)
            pos[start + 2 * tid] = (a > 0) ? running + temp[2 * tid] : -1;
        if (start + 2 * tid + 1 < end)
            pos[start + 2 * tid + 1] = (b > 0) ? running + temp[2 * tid + 1] : -1;
        __syncthreads();
        __syncthreads();
        if (tid == 0) s_running = block_total;
        __syncthreads();
    }
    if (tid == 0) totals[blockIdx.x] = block_total;
}

__global__ void scan_small_kernel(int* data, int n) {
    __shared__ int temp[512];
    int tid = threadIdx.x;
    int a = (2 * tid < n) ? data[2 * tid] : 0;
    int b = (2 * tid + 1 < n) ? data[2 * tid + 1] : 0;
    temp[2 * tid] = a;
    temp[2 * tid + 1] = b;
    __syncthreads();
    int offset = 1;
    for (int d = 256; d > 0; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            int ai = offset * (2 * tid + 1) - 1;
            int bi = offset * (2 * tid + 2) - 1;
            temp[bi] += temp[ai];
        }
        offset *= 2;
    }
    __syncthreads();
    if (tid == 0) temp[511] = 0;
    for (int d = 1; d < 512; d *= 2) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            int ai = offset * (2 * tid + 1) - 1;
            int bi = offset * (2 * tid + 2) - 1;
            int t = temp[ai];
            temp[ai] = temp[bi];
            temp[bi] += t;
        }
    }
    __syncthreads();
    if (2 * tid < n) data[2 * tid] = temp[2 * tid] + a;  // inclusive offsets
    if (2 * tid + 1 < n) data[2 * tid + 1] = temp[2 * tid + 1] + b;
}

__global__ void scatter_kernel(const float* A, const int* pos, const int* offsets, float* out,
                               int N, int span) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < N; i += stride) {
        int p = pos[i];
        if (p >= 0) {
            int b = i / span;
            int off = (b > 0) ? offsets[b - 1] : 0;
            out[p + off] = A[i];
        }
    }
}

// A, out are device pointers.
extern "C" void solve(const float* A, int N, float* out) {
    int blocks = (N + 511) / 512;
    if (blocks > 512) blocks = 512;
    if (blocks < 1) blocks = 1;
    int span = (N + blocks - 1) / blocks;

    // scan scratch cached across calls (workspace-caching pattern; the
    // per-call cudaMalloc/Free of the 200 MB pos buffer synchronizes and
    // was a large fraction of total)
    static int* pos = nullptr;
    static int* totals = nullptr;
    static size_t pcap = 0, tcap = 0;
    size_t pneed = (size_t)N * 4;
    if (pcap < pneed) {
        if (pos) cudaFree(pos);
        cudaMalloc(&pos, pneed);
        pcap = pneed;
    }
    size_t tneed = (size_t)blocks * 4;
    if (tcap < tneed) {
        if (totals) cudaFree(totals);
        cudaMalloc(&totals, tneed);
        tcap = tneed;
    }

    local_scan_kernel<<<blocks, BLOCK>>>(A, pos, totals, N, span);
    scan_small_kernel<<<1, BLOCK>>>(totals, blocks);
    {
        int scat_blocks = (N + 255) / 256;
        if (scat_blocks > 1024) scat_blocks = 1024;
        scatter_kernel<<<scat_blocks, 256>>>(A, pos, totals, out, N, span);
    }
    cudaDeviceSynchronize();

}
