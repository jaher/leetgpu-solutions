// Hamming Top-K Search (LeetGPU #122, medium): N codes of W=8 int32 words; per-code
// Hamming distance to a W-word query; output the k smallest-distance indices, ties by
// ascending index, sorted. Reference score = dist*N + index, topk smallest.
//
// Design: deterministic counting sort in three device-side passes (no host fold, no
// cross-space staging):
//   1. hist: one block per 256 codes; smem histogram per block flushed to a global
//      [block][bin] table (row 0 unused as scratch).
//   2. scan: ONE block folds the table — thread b (bin owner) runs a sequential
//      exclusive scan over blocks, emitting place_start[c][b] = bucket_start[b] +
//      sum_{c'<c} counts; bucket_start[b] itself = sum over bins < b of all counts.
//   3. place: one thread per code; rank = place_start[block][d] + same-bin
//      predecessors within its own block; every rank in [0,k) written exactly once.
// Distances are recomputed per pass (popcount is cheap; global traffic dominates).
// An earlier bitonic-chunk + merge design showed a data-dependent ordering anomaly
// on GB10 (see transcript); the counting sort is fully deterministic.

#include <cuda_runtime.h>

#define W_WORDS 8
#define NBINS 257                 // distances 0..256
#define CPB 256                   // codes per block

// per-block histogram: block c holds its chunk counts at [c+1][bin] (row 0 = zeros,
// written here so the scan kernel needs no separate memset)
__global__ void __launch_bounds__(256)
hist_kernel(const int* __restrict__ codes, const int* __restrict__ query,
            int* __restrict__ block_hist, int N) {
    __shared__ int s_cnt[NBINS];
    for (int b = threadIdx.x; b < NBINS; b += blockDim.x) s_cnt[b] = 0;
    __syncthreads();
    int begin = blockIdx.x * CPB;
    int end = min(begin + CPB, N);
    for (int j = begin + threadIdx.x; j < end; j += blockDim.x) {
        const int* row = codes + (size_t)j * W_WORDS;
        int d = 0;
        #pragma unroll
        for (int w = 0; w < W_WORDS; w++) d += __popc((unsigned)(row[w] ^ query[w]));
        atomicAdd(&s_cnt[d], 1);
    }
    __syncthreads();
    int* out = block_hist + (size_t)blockIdx.x * NBINS;
    for (int b = threadIdx.x; b < NBINS; b += blockDim.x) out[b] = s_cnt[b];
}

// Two-level fold (round 26). The single-block form ran ONE block of 257
// threads, each walking num_blocks (15625 at N=4M) DEPENDENT loads — measured
// at 32 GB/s = 13% of the ~250 GB/s wall, i.e. latency-bound, not
// bandwidth-bound, and 44.7% of total wall time. Splitting the BLOCK axis into
// SEG segments shortens every chain to num_blocks/SEG and puts SEG*ceil(NBINS/8)
// blocks to work instead of one.
//
//   segTot   : (bin, seg) -> seg_local[c][b] = running sum within the segment,
//              seg_tot[seg][b] = the segment's total.
//   binGrand : per-bin grand total over segments (chain SEG long).
//   bucketPrefix : the NBINS-wide prefix over bins — single block, 257 adds,
//              trivial next to the walks it separates.
//   segBase  : seg_base[seg][b] = bucket_start[b] + sum_{seg'<seg} seg_tot.
//   emit     : place_start[c][b] = seg_local[c][b] + seg_base[seg(c)][b].
//
// Traffic rises from 32 MB to ~96 MB, and it still wins by 43% because the
// single-level form was nowhere near the bandwidth bound. SEG=8 measured best
// (-43.1%); 4/16/32 gave -40.1%/-43.2%/-39.8%, so the choice is not sharp.
// Verified BIT-IDENTICAL to the single-block scan on the N=4M table.
#define HTK_BPB 8

__global__ void __launch_bounds__(HTK_BPB)
htk_segTot_kernel(const int* __restrict__ block_hist, int* __restrict__ seg_tot,
                  int* __restrict__ seg_local, int num_blocks, int seg_len) {
    int b = blockIdx.x * HTK_BPB + threadIdx.x;
    if (b >= NBINS) return;
    int seg = blockIdx.y;
    int c0 = seg * seg_len;
    int c1 = min(c0 + seg_len, num_blocks);
    int run = 0;
    for (int c = c0; c < c1; c++) {
        seg_local[(size_t)c * NBINS + b] = run;
        run += block_hist[(size_t)c * NBINS + b];
    }
    // one thread per bin: no guard needed, and a `threadIdx.x == 0` guard here
    // would silently drop bins 1..HTK_BPB-1 of every block.
    seg_tot[(size_t)seg * NBINS + b] = run;
}

__global__ void __launch_bounds__(HTK_BPB)
htk_binGrand_kernel(const int* __restrict__ seg_tot, int* __restrict__ binpref, int SEG) {
    int b = blockIdx.x * HTK_BPB + threadIdx.x;
    if (b >= NBINS) return;
    int t = 0;
    for (int s = 0; s < SEG; s++) t += seg_tot[(size_t)s * NBINS + b];
    binpref[b] = t;
}

__global__ void __launch_bounds__(257)
htk_bucketPrefix_kernel(const int* __restrict__ binpref, int* __restrict__ bucket_start) {
    __shared__ int s[NBINS];
    if (threadIdx.x == 0) {
        int run = 0;
        for (int b = 0; b < NBINS; b++) { s[b] = run; run += binpref[b]; }
    }
    __syncthreads();
    if (threadIdx.x < NBINS) bucket_start[threadIdx.x] = s[threadIdx.x];
}

__global__ void __launch_bounds__(HTK_BPB)
htk_segBase_kernel(const int* __restrict__ seg_tot, const int* __restrict__ bucket_start,
                   int* __restrict__ seg_base, int SEG) {
    int b = blockIdx.x * HTK_BPB + threadIdx.x;
    if (b >= NBINS) return;
    int run = bucket_start[b];
    for (int s = 0; s < SEG; s++) {
        seg_base[(size_t)s * NBINS + b] = run;
        run += seg_tot[(size_t)s * NBINS + b];
    }
}

__global__ void __launch_bounds__(HTK_BPB)
htk_emit_kernel(const int* __restrict__ seg_local, const int* __restrict__ seg_base,
                int* __restrict__ place_start, int num_blocks, int seg_len, int SEG) {
    int b = blockIdx.x * HTK_BPB + threadIdx.x;
    if (b >= NBINS) return;
    for (int s = 0; s < SEG; s++) {
        int c0 = s * seg_len;
        int c1 = min(c0 + seg_len, num_blocks);
        int base = seg_base[(size_t)s * NBINS + b];
        for (int c = c0; c < c1; c++)
            place_start[(size_t)c * NBINS + b] = seg_local[(size_t)c * NBINS + b] + base;
    }
}

// placement: one thread per code; rank = place_start[block][d] + same-bin
// predecessors within my block. The tie offset is computed WITHOUT rescanning
// predecessor rows (that cost 2.9ms of the 4.5ms total at N=4M): per warp,
// __match_any_sync groups lanes by distance — intra-warp tie = popc(mask &
// lanemask_lt); the warp's leader stores the warp's per-bin count in smem
// s_wc[warp][d]; after __syncthreads the cross-warp tie is the sum of the earlier
// warps' counts for my bin (7 smem reads). Deterministic: ties follow lane/tid ==
// code-index order.
__global__ void __launch_bounds__(256)
place_kernel(const int* __restrict__ codes, const int* __restrict__ query,
             const int* __restrict__ place_start, int* __restrict__ output,
             int N, int k) {
    __shared__ int s_wc[CPB / 32][NBINS];   // per-warp per-bin counts
    for (int i = threadIdx.x; i < (CPB / 32) * NBINS; i += blockDim.x)
        ((int*)s_wc)[i] = 0;               // dead-warp rows must read 0, not garbage
    __syncthreads();
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int d = 0;
    if (j < N) {
        const int* row = codes + (size_t)j * W_WORDS;
        #pragma unroll
        for (int w = 0; w < W_WORDS; w++) d += __popc((unsigned)(row[w] ^ query[w]));
    } else {
        d = -1;                            // dead lanes form their own match group
    }
    unsigned m = __match_any_sync(0xffffffffu, d);
    int intra = __popc(m & ((1u << lane) - 1));
    if (lane == __ffs(m) - 1 && d >= 0) s_wc[warp][d] = __popc(m);
    __syncthreads();
    int cross = 0;
    if (j < N) {
        for (int wq = 0; wq < warp; wq++) cross += s_wc[wq][d];
    }
    int r = place_start[(size_t)blockIdx.x * NBINS + d] + intra + cross;
    if (j < N && r < k) output[r] = j;
}

// codes, query, output are device pointers
extern "C" void solve(const int* codes, const int* query, int* output, int N, int k) {
    int num_blocks = (N + CPB - 1) / CPB;
    // per-block histogram + placement buffers cached across calls
    // (workspace-caching pattern; borderline at ~1.7% of total)
    static int* block_hist = nullptr;
    static int* place_start = nullptr;
    static size_t hcap = 0;
    // two-level scan scratch: seg_local aliases place_start (same shape),
    // seg_tot/seg_base are [SEG][NBINS], binpref/bucket_start are [NBINS].
    static int* seg_tot = nullptr;
    static int* seg_base = nullptr;
    static int* binpref = nullptr;
    static int* bucket_start = nullptr;
    static size_t scap = 0;
    size_t need = (size_t)num_blocks * NBINS * sizeof(int);
    if (hcap < need) {
        if (block_hist) cudaFree(block_hist);
        if (place_start) cudaFree(place_start);
        cudaMalloc(&block_hist, need);
        cudaMalloc(&place_start, need);
        hcap = need;
    }
    // SEG is chosen so each segment's chain is short but the extra passes stay
    // cheap; measured best at 8 (see the scan comment above).
    const int SEG = 8;
    size_t sneed = (size_t)SEG * NBINS * sizeof(int);
    if (scap < sneed) {
        if (seg_tot) cudaFree(seg_tot);
        if (seg_base) cudaFree(seg_base);
        if (!binpref) cudaMalloc(&binpref, NBINS * sizeof(int));
        if (!bucket_start) cudaMalloc(&bucket_start, NBINS * sizeof(int));
        if (seg_tot) cudaFree(seg_tot);
        if (seg_base) cudaFree(seg_base);
        cudaMalloc(&seg_tot, sneed);
        cudaMalloc(&seg_base, sneed);
        scap = sneed;
    }
    int seg_len = (num_blocks + SEG - 1) / SEG;
    int gbin = (NBINS + HTK_BPB - 1) / HTK_BPB;

    hist_kernel<<<num_blocks, 256>>>(codes, query, block_hist, N);
    // seg_local reuses place_start: segTot writes the within-segment running
    // sum there, emit adds seg_base on top and overwrites it in place.
    htk_segTot_kernel<<<dim3(gbin, SEG), HTK_BPB>>>(block_hist, seg_tot, place_start,
                                                    num_blocks, seg_len);
    htk_binGrand_kernel<<<gbin, HTK_BPB>>>(seg_tot, binpref, SEG);
    htk_bucketPrefix_kernel<<<1, 257>>>(binpref, bucket_start);
    htk_segBase_kernel<<<gbin, HTK_BPB>>>(seg_tot, bucket_start, seg_base, SEG);
    htk_emit_kernel<<<gbin, HTK_BPB>>>(place_start, seg_base, place_start, num_blocks,
                                       seg_len, SEG);
    place_kernel<<<num_blocks, CPB>>>(codes, query, place_start, output, N, k);
    cudaDeviceSynchronize();
}
