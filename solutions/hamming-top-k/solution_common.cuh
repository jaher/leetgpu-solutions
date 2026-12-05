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

// single-block fold: thread b owns bin b and walks blocks 0..num_blocks-1 in order,
// keeping the running place_start; bucket_start[b] (sum over bins < b) is folded in
// by a preliminary per-bin total pass. num_blocks*NBINS fits in global (16MB at
// N=4M); one block streaming 16MB is a fraction of a millisecond.
__global__ void __launch_bounds__(257)
scan_kernel(const int* __restrict__ block_hist, int* __restrict__ place_start,
            int num_blocks, int N) {
    __shared__ int s_tot[NBINS];      // total count per bin
    __shared__ int s_start[NBINS];    // bucket_start per bin
    // per-bin totals: thread b sums block_hist[c][b] over all c
    int b = threadIdx.x;
    int tot = 0;
    if (b < NBINS) {
        for (int c = 0; c < num_blocks; c++) tot += block_hist[(size_t)c * NBINS + b];
        s_tot[b] = tot;
    }
    __syncthreads();
    if (b == 0) {
        int run = 0;
        for (int bb = 0; bb < NBINS; bb++) { s_start[bb] = run; run += s_tot[bb]; }
    }
    __syncthreads();
    // sequential exclusive scan over blocks for my bin, emitting place_start
    if (b < NBINS) {
        int run = s_start[b];
        for (int c = 0; c < num_blocks; c++) {
            place_start[(size_t)c * NBINS + b] = run;
            run += block_hist[(size_t)c * NBINS + b];
        }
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
    size_t need = (size_t)num_blocks * NBINS * sizeof(int);
    if (hcap < need) {
        if (block_hist) cudaFree(block_hist);
        if (place_start) cudaFree(place_start);
        cudaMalloc(&block_hist, need);
        cudaMalloc(&place_start, need);
        hcap = need;
    }
    hist_kernel<<<num_blocks, 256>>>(codes, query, block_hist, N);
    scan_kernel<<<1, 257>>>(block_hist, place_start, num_blocks, N);
    place_kernel<<<num_blocks, CPB>>>(codes, query, place_start, output, N, k);
    cudaDeviceSynchronize();
}
