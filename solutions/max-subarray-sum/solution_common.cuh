// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

#define BLOCK 256

// Max subarray sum of FIXED window size (LeetGPU #51): sliding window.
// output[0] = max over windows input[i..i+W-1] of their sum, int32.
//
// Design: two-phase. Phase 1 computes all window sums W_i = prefix[i+W] -
// prefix[i] via an exclusive prefix-sum pass (two-level Blelloch, same
// structure as solutions/prefix-sum); phase 2 is a max-reduction over the
// N-W+1 window sums (grid-stride + shuffle + atomicMax on unsigned ordered
// ints to handle negatives). N=50000, W=25000 in the perf test.
__global__ void scan_chunk_kernel(const int* input, int* prefix, int* partials, int N,
                                  int n_chunks) {
    // each block computes an exclusive scan of its 2*BLOCK chunk into prefix
    __shared__ int temp[512];
    int base = blockIdx.x * 512;
    int tid = threadIdx.x;
    int a = (base + 2 * tid < N) ? input[base + 2 * tid] : 0;
    int b = (base + 2 * tid + 1 < N) ? input[base + 2 * tid + 1] : 0;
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
        if (partials) partials[blockIdx.x] = temp[511];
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
    // EXCLUSIVE scan output (window sums use prefix[i+W] - prefix[i]);
    // scan_small below is inclusive (offsets need chunk totals)
    if (base + 2 * tid < N) prefix[base + 2 * tid] = temp[2 * tid];
    if (base + 2 * tid + 1 < N) prefix[base + 2 * tid + 1] = temp[2 * tid + 1];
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
    if (2 * tid < n) data[2 * tid] = temp[2 * tid] + a;
    if (2 * tid + 1 < n) data[2 * tid + 1] = temp[2 * tid + 1] + b;
}

__global__ void add_offsets_kernel(int* prefix, const int* offsets, int N) {
    int base = blockIdx.x * 512;
    int off = (blockIdx.x > 0) ? offsets[blockIdx.x - 1] : 0;
    int idx = base + threadIdx.x;
    if (idx < N) prefix[idx] += off;
    idx += 256;
    if (idx < N) prefix[idx] += off;
}

// Order-preserving map int -> unsigned: flip ONLY the sign bit (two's
// complement bit order is already monotone for same-sign values).
__host__ __device__ __forceinline__ unsigned int_to_ordered(int v) {
    return (unsigned)v ^ 0x80000000u;
}

__global__ void max_windows_kernel(const int* prefix, unsigned* out_ordered, int n_windows,
                                   int W) {
    // prefix[0]=0 and prefix[i] = sum input[0..i-1] (exclusive scan of input,
    // written at prefix+1 by the scan phase — caller passes the +1 pointer)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    unsigned best = 0x80000000u;  // ordered(-INF) placeholder = most negative
    // ordered mapping: most-negative int maps to 0x7fffffff... compute the
    // true floor: ordered(INT_MIN) = INT_MIN ^ 0xffffffff = 0x7fffffff
    best = int_to_ordered(-2147483647 - 1);
    for (int i = idx; i < n_windows; i += stride) {
        int s = prefix[i + W] - prefix[i];
        unsigned o = int_to_ordered(s);
        if (o > best) best = o;
    }
    for (int off = 16; off > 0; off >>= 1) {
        unsigned v = __shfl_down_sync(0xffffffffu, best, off);
        if (v > best) best = v;
    }
    if ((threadIdx.x & 31) == 0) atomicMax(out_ordered, best);
}

// input, output are device pointers. Platform zeroes output... but 0 is a
// VALID max value; the reference overwrites output[0] entirely. We write
// (not accumulate) at the end, so the pre-zero doesn't matter.
extern "C" void solve(const int* input, int* output, int N, int window_size) {
    int n_windows = N - window_size + 1;
    if (n_windows <= 0 || window_size <= 0) {
        // degenerate: match reference behavior (it would crash/UB upstream;
        // not in the test set)
        return;
    }
    if (n_windows == 1) {
        // single window: sum input[0..W-1] directly
        // reuse the prefix machinery is overkill; small kernel:
        // (handled by the general path below anyway)
    }

    // prefix layout: prefix[0]=0 sentinel; prefix[1..N] = exclusive scan of
    // input (prefix[1+i] = sum input[0..i-1]); prefix[N+1] = total sum.
    // Window i (0-based) sum = prefix[1+i+W] - prefix[1+i], and i+W can be N,
    // which reads prefix[N+1] = total. Slots needed: N+2.
    int np = N + 2;
    // prefix + scan partials cached across calls (workspace-caching
    // pattern; at 0.037 ms total the per-call malloc/free pairs are a
    // large fraction)
    static int* prefix = nullptr;
    static int* partials = nullptr;
    static size_t pcap = 0, partcap = 0;
    size_t pneed = (size_t)np * sizeof(int);
    size_t partneed = (size_t)((np + 511) / 512) * sizeof(int);
    if (pcap < pneed) {
        if (prefix) cudaFree(prefix);
        cudaMalloc(&prefix, pneed);
        pcap = pneed;
    }
    if (partcap < partneed) {
        if (partials) cudaFree(partials);
        cudaMalloc(&partials, partneed);
        partcap = partneed;
    }
    cudaMemset(prefix, 0, sizeof(int));  // prefix[0] = 0
    // scan input into prefix[1..N]: scan the array, then shift by one slot.
    // Simplest: scan input in place into prefix+1 as EXCLUSIVE scan of input.
    int chunks = (N + 511) / 512;
    scan_chunk_kernel<<<chunks, 256>>>(input, prefix + 1, partials, N, chunks);
    scan_small_kernel<<<1, 256>>>(partials, chunks);
    add_offsets_kernel<<<chunks, 256>>>(prefix + 1, partials, N);
    // total sum (exclusive scan at position N) = scanned partials total
    int total_sum;
    cudaMemcpy(&total_sum, partials + chunks - 1, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(prefix + 1 + N, &total_sum, sizeof(int), cudaMemcpyHostToDevice);

    // max over window sums
    // ordered-min scratch also cached (re-inited each call)
    static unsigned* d_out_ordered = nullptr;
    if (!d_out_ordered) cudaMalloc(&d_out_ordered, 4);
    unsigned most_neg = int_to_ordered(-2147483647 - 1);
    cudaMemcpy(d_out_ordered, &most_neg, 4, cudaMemcpyHostToDevice);
    int threads = 256;
    int blocks = (n_windows + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    max_windows_kernel<<<blocks, threads>>>(prefix + 1, d_out_ordered, n_windows, window_size);

    // convert ordered -> int and write to output
    unsigned h_ord;
    cudaMemcpy(&h_ord, d_out_ordered, 4, cudaMemcpyDeviceToHost);
    int result = (int)(h_ord ^ 0x80000000u);
    cudaMemcpy(output, &result, 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
}
