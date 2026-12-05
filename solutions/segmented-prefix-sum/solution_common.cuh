// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Segmented Exclusive Prefix Sum (LeetGPU #70): values (N,) fp32, flags
// (N,) int32 (1 = segment start). output[i] = exclusive prefix sum WITHIN
// i's segment: out[i] = global_excl[i] - global_excl[segment_start(i)].
// tol 0.001/0.001. Perf: N=50M, segments of 256.
//
// Design (same fixed-512-span trick as stream-compaction, v3):
//   kernel 1: one pass computing the global exclusive scan of values with
//     span-capped blocks (<=512 blocks, span = ceil(N/512)); block totals
//     scanned by a single block; each thread then computes
//     out[i] = gexcl[i] - gexcl_at_segment_start.
// The segment-start lookup: thread walks with a "current segment offset"
// register — but a thread's elements are strided, so instead we store for
// each i the global exclusive value AND let a second pass resolve segment
// starts by walking segments... simplest correct: each thread i needs
// gexcl[start(i)]. Compute seg_start_excl via a separate pass: scan flags
// to find starts, then propagate. That's another scan.
//
// Simpler formulation: segmented scan = for each i, out[i] = sum of values
// in the same segment BEFORE i. Compute with a single kernel where each
// thread handles one segment start and walks forward until the next flag?
// Segments average 256 (perf), worst case could be N... risky.
//
// Robust approach: global exclusive scan (values) + global exclusive scan
// of a "segment-start global-excl" gather:
//   1. gexcl = exclusive scan of values (span machinery).
//   2. start_val[i] = (flags[i] ? gexcl[i] : propagate) — this is itself a
//      segmented propagation. Do it with a second span pass: kernel 2
//      computes for each span the last segment start within it and its
//      gexcl; threads then walk backward to their segment start.
// Both walks are O(N). Implement:
//   kernel2: per span (same spans), each thread walks BACKWARD from its i
//   to the nearest flags=1 at j<=i, reading gexcl[j]. Worst case O(span)
//   per thread — for 256-avg segments that's ~256 reads/thread worst case.
//   Memory-bound but correct. Optimize later if needed.
//
// Final: out[i] = gexcl[i] - gexcl[start(i)].
#define BLOCK 256

__global__ void excl_scan_kernel(const float* values, float* gexcl, float* totals, int N,
                                 int span) {
    __shared__ float temp[512];
    __shared__ float block_total;
    int base = blockIdx.x * span;
    int end = min(base + span, N);
    int tid = threadIdx.x;
    if (tid == 0) block_total = 0.0f;
    __syncthreads();

    __shared__ float s_running;
    if (tid == 0) s_running = 0.0f;
    __syncthreads();

    for (int start = base; start < end; start += 512) {
        float a = (start + 2 * tid < end) ? values[start + 2 * tid] : 0.0f;
        float b = (start + 2 * tid + 1 < end) ? values[start + 2 * tid + 1] : 0.0f;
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
            temp[511] = 0.0f;
        }
        for (int d = 1; d < 512; d *= 2) {
            offset >>= 1;
            __syncthreads();
            if (tid < d) {
                int ai = offset * (2 * tid + 1) - 1;
                int bi = offset * (2 * tid + 2) - 1;
                float t = temp[ai];
                temp[ai] = temp[bi];
                temp[bi] += t;
            }
        }
        __syncthreads();
        float running = s_running;
        if (start + 2 * tid < end) gexcl[start + 2 * tid] = running + temp[2 * tid];
        if (start + 2 * tid + 1 < end) gexcl[start + 2 * tid + 1] = running + temp[2 * tid + 1];
        __syncthreads();
        if (tid == 0) s_running = block_total;
        __syncthreads();
    }
    if (tid == 0) totals[blockIdx.x] = block_total;
}

__global__ void scan_small_float_kernel(float* data, int n) {
    __shared__ float temp[512];
    int tid = threadIdx.x;
    float a = (2 * tid < n) ? data[2 * tid] : 0.0f;
    float b = (2 * tid + 1 < n) ? data[2 * tid + 1] : 0.0f;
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
    if (tid == 0) temp[511] = 0.0f;
    for (int d = 1; d < 512; d *= 2) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            int ai = offset * (2 * tid + 1) - 1;
            int bi = offset * (2 * tid + 2) - 1;
            float t = temp[ai];
            temp[ai] = temp[bi];
            temp[bi] += t;
        }
    }
    __syncthreads();
    if (2 * tid < n) data[2 * tid] = temp[2 * tid] + a;
    if (2 * tid + 1 < n) data[2 * tid + 1] = temp[2 * tid + 1] + b;
}

// apply span offsets to gexcl (making it the true global exclusive scan)
__global__ void add_span_offsets_kernel(float* gexcl, const float* offsets, int N, int span) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < N; i += stride) {
        int b = i / span;
        float off = (b > 0) ? offsets[b - 1] : 0.0f;
        gexcl[i] += off;
    }
}

// out[i] = gexcl[i] - gexcl[start of i's segment]: backward walk per thread
__global__ void segment_resolve_kernel(const float* gexcl, const int* flags, float* out, int N,
                                       int span) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < N; i += stride) {
        int j = i;
        while (j > 0 && !flags[j]) j--;
        out[i] = gexcl[i] - gexcl[j];
    }
}

// values, flags, output are device pointers
extern "C" void solve(const float* values, const int* flags, float* output, int N) {
    int blocks = (N + 511) / 512;
    if (blocks > 512) blocks = 512;
    if (blocks < 1) blocks = 1;
    int span = (N + blocks - 1) / blocks;

    // global exclusive-scan scratch cached across calls (workspace-
    // caching pattern; the per-call cudaMalloc/Free of the 200 MB buffer
    // synchronizes and was 5-10% of total)
    static float* gexcl = nullptr;
    static float* totals = nullptr;
    static size_t gcap = 0, tcap = 0;
    size_t gneed = (size_t)N * 4;
    if (gcap < gneed) {
        if (gexcl) cudaFree(gexcl);
        cudaMalloc(&gexcl, gneed);
        gcap = gneed;
    }
    size_t tneed = (size_t)blocks * 4;
    if (tcap < tneed) {
        if (totals) cudaFree(totals);
        cudaMalloc(&totals, tneed);
        tcap = tneed;
    }

    excl_scan_kernel<<<blocks, BLOCK>>>(values, gexcl, totals, N, span);
    scan_small_float_kernel<<<1, BLOCK>>>(totals, blocks);
    {
        int b2 = (N + 255) / 256;
        if (b2 > 1024) b2 = 1024;
        add_span_offsets_kernel<<<b2, 256>>>(gexcl, totals, N, span);
        segment_resolve_kernel<<<b2, 256>>>(gexcl, flags, output, N, span);
    }
    cudaDeviceSynchronize();

}
