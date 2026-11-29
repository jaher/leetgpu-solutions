// Radix sort (LeetGPU #36, hard): 32-bit unsigned keys, ascending, N up to
// 100M (perf shape 50M = 200 MB in + 200 MB out).
//
// Design: LSD radix, four 8-bit digit passes. Each pass = three kernels:
//   1. hist_kernel: block per 4096-element chunk; block-local 256-bin smem
//      histogram; write per-block partials to global hist[b*256 + digit].
//   2. scan_kernel (single block): two products in one launch —
//      (a) per-(block, digit) exclusive prefix: thread per digit column sums
//      hist[b'*256 + d] for b' < b into rank[b*256 + d] (nblocks sequential
//      adds per thread, 256 threads in parallel);
//      (b) global base[d] = total counts of all digits < d (thread-0 scan of
//      the 256 column totals).
//   3. scatter_kernel: STABLE positioning — this is the crux. Radix sort
//      requires per-pass stability (equal digit ≠ equal key: elements sharing
//      a digit but differing in lower bytes must keep their relative order).
//      A global atomicAdd ticket scatters same-digit elements in ARRIVAL
//      order, which is not index order — inverting lower-byte order and
//      corrupting the sort (the exact bug this file's first draft had).
//      Stable ranking, smallest scope first:
//        intra-warp: __match_any_sync(mask of same digit) +
//        popc(m & lanemask_lt) — index-ordered within the warp;
//        inter-warp: leader writes popc(m) to s_warp[warp][digit];
//        after __syncthreads, each element adds the sum of all EARLIER warps'
//        counts for its digit (8 warps max, one smem read each);
//        inter-block: rank[b*256 + digit] from the scan kernel.
//      pos = base[d] + rank[b*256+d] + warp_prefix + intra. Fully stable:
//      index order at every aggregation level.
// Digit extract: (key >> shift) & 0xFF at shifts 0/8/16/24; ping-pong buffers.
#include <cuda_runtime.h>
#include <stdint.h>

#define RS_CHUNK 1024

// 1. per-block digit histogram
__global__ void __launch_bounds__(256)
rs_hist_kernel(const uint32_t* __restrict__ keys, uint32_t* __restrict__ hist,
               int n, int shift) {
    __shared__ uint32_t s_cnt[256];
    int block = blockIdx.x;
    int base = block * RS_CHUNK;
    int end = min(base + RS_CHUNK, n);
    for (int d = threadIdx.x; d < 256; d += blockDim.x) s_cnt[d] = 0;
    __syncthreads();
    for (int i = base + threadIdx.x; i < end; i += blockDim.x)
        atomicAdd(&s_cnt[(keys[i] >> shift) & 0xFF], 1);
    __syncthreads();
    uint32_t* out = hist + (size_t)block * 256;
    for (int d = threadIdx.x; d < 256; d += blockDim.x) out[d] = s_cnt[d];
}

// 2. single-block scan: rank[b][d] = base[d] + sum_{b'<b} hist[b'][d];
//    base[d] = sum of totals of digits < d
__global__ void __launch_bounds__(256)
rs_scan_kernel(const uint32_t* __restrict__ hist, uint32_t* __restrict__ rank,
               uint32_t* __restrict__ base, int nblocks) {
    // thread d sums its digit column, producing running per-block prefixes
    int d = threadIdx.x;
    uint32_t run = 0;
    // column total first (for base)
    uint32_t tot = 0;
    for (int b = 0; b < nblocks; b++) tot += hist[(size_t)b * 256 + d];
    // shared column totals for the base scan
    __shared__ uint32_t s_tot[256];
    s_tot[d] = tot;
    __syncthreads();
    if (d == 0) {
        uint32_t r = 0;
        for (int dd = 0; dd < 256; dd++) {
            base[dd] = r;
            r += s_tot[dd];
        }
    }
    __syncthreads();
    // per-block exclusive prefix along the block axis (WITHOUT base — the
    // scatter adds base[d] itself; folding it here would double-count)
    run = 0;
    for (int b = 0; b < nblocks; b++) {
        rank[(size_t)b * 256 + d] = run;
        run += hist[(size_t)b * 256 + d];
    }
}

// 3. stable scatter: match_any intra-warp rank + warp prefix + block prefix.
// Grid/block geometry MUST match the rank granularity: one 1024-thread block
// per RS_CHUNK, one element per thread — block b's rank row rank[b*256+d]
// covers exactly this block's elements.
__global__ void __launch_bounds__(1024)
rs_scatter_kernel(const uint32_t* __restrict__ keys, uint32_t* __restrict__ out,
                  const uint32_t* __restrict__ base, const uint32_t* __restrict__ rank,
                  int n, int shift) {
    __shared__ uint32_t s_warp[32][256];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    // zero the warp-count table before any accumulation
    for (int i = tid; i < 32 * 256; i += 1024) s_warp[i / 256][i % 256] = 0;
    __syncthreads();
    const int gidx = blockIdx.x * RS_CHUNK + tid;   // one element per thread
    const int block = blockIdx.x;              // rank row = this block
    uint32_t k = 0;
    int d = 0;
    if (gidx < n) {
        k = keys[gidx];
        d = (int)((k >> shift) & 0xFF);
    }
    // intra-warp: rank among same-digit live lanes (dead lanes excluded —
    // their counts would inflate the last block's digit-0 prefix)
    unsigned m = 0;
    bool live = (gidx < n);
    if (live) m = __match_any_sync(__activemask(), d);
    uint32_t intra = live ? (uint32_t)__popc(m & ((1u << lane) - 1)) : 0u;
    // leader accumulates the warp's per-digit count
    if (live && lane == __ffs(m) - 1) atomicAdd(&s_warp[warp][d], __popc(m));
    __syncthreads();
    // warp prefix: sum of earlier warps' counts for my digit (32 reads max)
    uint32_t wpre = 0;
    if (live) {
        for (int w = 0; w < warp; w++) wpre += s_warp[w][d];
    }
    if (!live) return;
    uint32_t pos = base[d] + rank[(size_t)block * 256 + d] + wpre + intra;
    out[pos] = k;
}

// input, output are device pointers (uint32 arrays of n elements)
extern "C" void solve(const uint32_t* input, uint32_t* output, int n) {
    uint32_t *hist, *rank, *base;
    int nblocks = (n + RS_CHUNK - 1) / RS_CHUNK;
    cudaMalloc(&hist, (size_t)nblocks * 256 * 4);
    cudaMalloc(&rank, (size_t)nblocks * 256 * 4);
    cudaMalloc(&base, 256 * 4);
    uint32_t* src = (uint32_t*)input;
    uint32_t* dst = output;
    for (int pass = 0; pass < 4; pass++) {
        int shift = pass * 8;
        rs_hist_kernel<<<nblocks, 256>>>(src, hist, n, shift);
        rs_scan_kernel<<<1, 256>>>(hist, rank, base, nblocks);
        rs_scatter_kernel<<<nblocks, 1024>>>(src, dst, base, rank, n, shift);
        uint32_t* t = src; src = dst; dst = t;
    }
    // 4 swaps -> src points at the buffer holding the final result
    if (src != output) {
        cudaMemcpy(output, src, (size_t)n * 4, cudaMemcpyDeviceToDevice);
    }
    cudaDeviceSynchronize();
    cudaFree(hist); cudaFree(rank); cudaFree(base);
}
