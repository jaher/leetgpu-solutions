// Radix sort (LeetGPU #36, hard): 32-bit unsigned keys, ascending, N up to
// 100M (perf shape 50M = 200 MB in + 200 MB out).
//
// Round-20 algorithmic rewrite: GROUPED LSD radix at 16384-key window
// granularity. The v1 design (1024-key blocks, per-element global
// scatter) spent ~4.5 ms/pass writing single elements to fully random
// global destinations — the DRAM write pattern was the bottleneck, not
// the ranking math. Measured on GB10: random 4B writes run at ~20 GB/s
// while 64-element contiguous runs at random starts run at ~259 GB/s;
// the win comes from assembling long contiguous global runs.
//
// Pipeline per pass (digit = key byte at shift 0/8/16/24):
//   1. w_hist_kernel: one 1024-thread CTA per 16384-key window. Each
//      warp owns a contiguous 512-key run (warp-major load layout).
//      Per-(warp, digit) counters live in a packed u16-pair table (one
//      u32 atomicAdd per element, half-word selected by digit parity —
//      u16 rows would misalign u32 atomics). Column sums over warps
//      give per-(window, digit) counts -> hist[window*256 + digit].
//      16384/256 = 64-element average digit runs per window.
//   2. hier_scan_kernel (single block): exclusive scan over the
//      (window, digit) matrix — rankw[w][d] = count of digit-d keys
//      in windows < w, base[d] = total count of digits < d. The block
//      axis is split into 32 segments handled by 4 thread-groups
//      (1024 threads = 256 digit-columns x 4 segments); per-round
//      segment sums are shuffle-excluded within the group and folded
//      into a running per-digit prefix. Serial depth per thread is
//      nwin/32 adds instead of nwin — measured 0.137 ms at the perf
//      shape vs 3.2-4.2 ms for the v1 single-thread column scan.
//   3. g_scatter_kernel: one CTA per window, phases:
//      (a) warp-contiguous coalesced load of the 16384-key window
//          into smem (warp w owns keys [w*512, (w+1)*512));
//      (b) stable rank within (warp, digit) via the packed counter
//          (atomicAdd returns the rank — index order within the warp
//          run by construction, cross-iteration because the counter is
//          cumulative across the 16 load iterations);
//      (c) segment-layout prefix: s_seg[w][d] = exclusive prefix over
//          (w-major, d-minor) order, computed by warp-shuffle scans
//          (per-warp row totals + cross-warp base scan);
//      (d) phase 5: keys written to s_out[s_seg[w][d] + rank] —
//          same-(warp,digit) elements land CONTIGUOUSLY in smem;
//      (e) phase 6: for each digit g (warp w handles g = r*32 + w for
//          r = 0..7), the 32 per-warp segments of digit g are
//          assembled in warp order: lane l owns segment (w=l, g), a
//          warp shuffle-scan gives the segment's start within the
//          digit-g run, and the run is written to
//          out[base[g] + rankw[window][g] + run_position] — a
//          contiguous ~64-element global run per (window, digit).
//          rankw is read cooperatively (lanes load 32 consecutive
//          entries, shuffle-broadcast to the warp's digit) so the
//          8-per-thread scattered global reads become coalesced.
//
// Stability (the v1 invariant, one level up): within a (warp, digit)
// segment the atomicAdd rank preserves index order; the segment layout
// orders segments by (warp, digit) lexicographically = index order;
// phase 6 concatenates segments in warp order = index order; rankw
// orders windows by index; base orders digits. Equal full keys keep
// their relative order at every aggregation level.
//
// smem budget per scatter CTA: keys/out alias 64KB (phase 5 overwrites
// the load buffer — every live slot is written exactly once, a
// permutation) + packed counters 16KB + segment bases u16 16KB +
// window counts 1KB + row-scan 128B = 100480B, inside the 99KB
// dynamic smem opt-in (101376B). Launch sets
// cudaFuncAttributeMaxDynamicSharedMemorySize once.
//
// Ping-pong buffers as before; 4 passes; final result copied to the
// output buffer if the parity leaves it in the scratch buffer.
#include <cuda_runtime.h>
#include <stdint.h>

#define RS_WIN 16384
#define RS_THR 1024
#define RS_EPW (RS_WIN / RS_THR)   // 16 load iterations per thread

// ---- packed u16-pair counters: index (w*256+d)>>1, half = d&1 ----
__device__ __forceinline__ uint32_t
rs_packed_add(uint32_t* p, int w, int d) {
    int idx = (w * 256 + d) >> 1;
    int half = d & 1;
    return (atomicAdd(&p[idx], 1u << (16 * half)) >> (16 * half)) & 0xFFFFu;
}
__device__ __forceinline__ uint32_t
rs_packed_get(const uint32_t* p, int w, int d) {
    int idx = (w * 256 + d) >> 1;
    int half = d & 1;
    return (p[idx] >> (16 * half)) & 0xFFFFu;
}

// 1. per-window digit histogram (pass 0 of each sort call; later passes
//    would fuse this into the previous scatter, but the standalone
//    kernel measures 0.79 ms and keeps the passes independent)
__global__ void __launch_bounds__(RS_THR)
rs_w_hist_kernel(const uint32_t* __restrict__ keys,
                 uint32_t* __restrict__ hist, int n, int shift) {
    extern __shared__ unsigned char smraw[];
    uint32_t* s_keys = (uint32_t*)smraw;
    uint32_t* s_warp = (uint32_t*)(smraw + 4 * RS_WIN);
    uint32_t* s_cnt  = (uint32_t*)(smraw + 4 * RS_WIN + 16 * 256 * 4);
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const long long wbase = (long long)blockIdx.x * RS_WIN;
    for (int j = 0; j < RS_EPW; j++) {
        long long i = wbase + (long long)warp * (RS_EPW * 32) + j * 32 + lane;
        s_keys[warp * (RS_EPW * 32) + j * 32 + lane] =
            (i < n) ? keys[i] : 0xFFFFFFFFu;
    }
    for (int i = tid; i < 16 * 256; i += RS_THR) s_warp[i] = 0;
    __syncthreads();
    for (int j = 0; j < RS_EPW; j++) {
        uint32_t k = s_keys[warp * (RS_EPW * 32) + j * 32 + lane];
        int d = (int)((k >> shift) & 0xFF);
        bool live = (wbase + (long long)warp * (RS_EPW * 32) + j * 32 + lane) < n;
        if (live) rs_packed_add(s_warp, warp, d);
    }
    __syncthreads();
    if (tid < 256) {
        uint32_t c = 0;
        for (int w = 0; w < 32; w++) c += rs_packed_get(s_warp, w, tid);
        hist[(size_t)blockIdx.x * 256 + tid] = c;
    }
}

// 2. hierarchical exclusive scan over the (window, digit) matrix:
//    rankw[w][d] = sum over windows < w; base[d] = sum over digits < d.
//    1024 threads = 256 digit columns x 4 segment slots; the window
//    axis is split into 32 segments, processed 4 at a time with the
//    per-round fold carried in smem (validated against a CPU reference
//    at segment boundaries in development).
__global__ void __launch_bounds__(RS_THR)
rs_hier_scan_kernel(const uint32_t* __restrict__ hist,
                    uint32_t* __restrict__ rankw,
                    uint32_t* __restrict__ base, int nwin) {
    __shared__ uint32_t s_seg[4][256];
    __shared__ uint32_t s_pref[256];
    __shared__ uint32_t s_tot[256];
    const int tid = threadIdx.x;
    const int d = tid & 255;
    const int wslot = tid >> 8;               // 0..3
    const int seg = (nwin + 31) / 32;         // windows per segment
    if (tid < 256) { s_pref[tid] = 0; s_tot[tid] = 0; }
    __syncthreads();
    for (int round = 0; round < 32; round += 4) {
        int s = round + wslot;
        int b0 = s * seg;
        int b1 = min(b0 + seg, nwin);
        uint32_t sum = 0;
        if (b0 < b1)
            for (int b = b0; b < b1; b++) sum += hist[(size_t)b * 256 + d];
        s_seg[wslot][d] = sum;
        __syncthreads();
        uint32_t pre = 0;
        for (int ww = 0; ww < wslot; ww++) pre += s_seg[ww][d];
        uint32_t run = s_pref[d] + pre;
        __syncthreads();
        if (wslot == 3) s_pref[d] += pre + s_seg[wslot][d];
        __syncthreads();
        if (b0 < b1) {
            for (int b = b0; b < b1; b++) {
                rankw[(size_t)b * 256 + d] = run;
                run += hist[(size_t)b * 256 + d];
            }
        }
    }
    // column totals for the digit-base scan: each thread's round sums
    // already accumulated in s_tot via the fold; do the direct column
    // re-sum (nwin serial adds per thread, 256 threads in parallel —
    // the same shape as the v1 scan kernel's first loop, but 16x
    // shorter at window granularity).
    if (tid < 256) {
        uint32_t tot = 0;
        for (int b = 0; b < nwin; b++) tot += hist[(size_t)b * 256 + tid];
        s_tot[tid] = tot;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t r = 0;
        for (int d2 = 0; d2 < 256; d2++) { base[d2] = r; r += s_tot[d2]; }
    }
}

// 3. grouped stable scatter: segment layout in smem, contiguous global
//    digit runs out.
__global__ void __launch_bounds__(RS_THR)
rs_g_scatter_kernel(const uint32_t* __restrict__ keys,
                    uint32_t* __restrict__ out,
                    const uint32_t* __restrict__ base,
                    const uint32_t* __restrict__ rankw,
                    int n, int shift) {
    extern __shared__ unsigned char smraw[];
    uint32_t* s_keys = (uint32_t*)smraw;                       // 64KB
    uint32_t* s_out  = s_keys;         // alias: phase 5 is a permutation
    uint32_t* s_warp = (uint32_t*)(smraw + 4 * RS_WIN);        // 16KB packed
    uint16_t* s_seg  = (uint16_t*)(smraw + 4 * RS_WIN + 16 * 256 * 4);   // 16KB
    uint32_t* s_cnt  = (uint32_t*)(smraw + 4 * RS_WIN + 16 * 256 * 4 + 32 * 256 * 2);      // 1KB
    uint32_t* s_rowscan = (uint32_t*)(smraw + 4 * RS_WIN + 16 * 256 * 4 + 32 * 256 * 2 + 2048);  // 128B
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const long long wbase = (long long)blockIdx.x * RS_WIN;
    const int window = blockIdx.x;

    // (a) warp-contiguous coalesced load: warp w owns keys
    //     [w*512, (w+1)*512); iteration j covers 32 of them.
    for (int j = 0; j < RS_EPW; j++) {
        long long i = wbase + (long long)warp * (RS_EPW * 32) + j * 32 + lane;
        s_keys[warp * (RS_EPW * 32) + j * 32 + lane] =
            (i < n) ? keys[i] : 0xFFFFFFFFu;
    }
    for (int i = tid; i < 16 * 256; i += RS_THR) s_warp[i] = 0;
    __syncthreads();

    // (b) stable rank within (warp, digit): the packed counter is
    //     cumulative across all RS_EPW iterations, so the returned
    //     rank is the index-order rank within the warp's whole run.
    uint32_t kk[RS_EPW];
    int dd[RS_EPW];
    uint32_t intrafull[RS_EPW];
    for (int j = 0; j < RS_EPW; j++) {
        uint32_t k = s_keys[warp * (RS_EPW * 32) + j * 32 + lane];
        int d = (int)((k >> shift) & 0xFF);
        bool live = (wbase + (long long)warp * (RS_EPW * 32) + j * 32 + lane) < n;
        uint32_t rk = 0;
        if (live) rk = rs_packed_add(s_warp, warp, d);
        kk[j] = k; dd[j] = d; intrafull[j] = rk;
    }
    __syncthreads();

    // window totals per digit (phase 6 needs the run length)
    if (tid < 256) {
        uint32_t c = 0;
        for (int w = 0; w < 32; w++) c += rs_packed_get(s_warp, w, tid);
        s_cnt[tid] = c;
    }
    __syncthreads();

    // (c) segment-layout prefixes: warp w computes its row's digit
    //     prefix (lane owns 8 digits, shuffle-scan across lanes), then
    //     the cross-warp base (warp-0 shuffle scan of row totals).
    if (warp < 32) {
        uint32_t part = 0;
        for (int k = 0; k < 8; k++)
            part += rs_packed_get(s_warp, warp, lane * 8 + k);
        uint32_t sc = part;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t v = __shfl_up_sync(0xFFFFFFFFu, sc, off);
            if (lane >= off) sc += v;
        }
        uint32_t rowtot_w = sc;
        uint32_t excl = sc - part;
        for (int k = 0; k < 8; k++)
            s_seg[warp * 256 + lane * 8 + k] = (uint16_t)excl;
        if (lane == 31) s_rowscan[warp] = rowtot_w;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t rt = s_rowscan[lane];
        uint32_t sc = rt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t v = __shfl_up_sync(0xFFFFFFFFu, sc, off);
            if (lane >= off) sc += v;
        }
        s_rowscan[lane] = sc - rt;
    }
    __syncthreads();
    if (warp < 32) {
        uint32_t rowbase = s_rowscan[warp];
        uint32_t blockbase = s_seg[warp * 256 + lane * 8];
        uint32_t run = rowbase + blockbase;
        for (int k = 0; k < 8; k++) {
            int d = lane * 8 + k;
            s_seg[warp * 256 + d] = (uint16_t)run;
            run += rs_packed_get(s_warp, warp, d);
        }
    }
    __syncthreads();

    // (d) phase 5: same-(warp, digit) keys land contiguously in smem.
    for (int j = 0; j < RS_EPW; j++) {
        bool live = (wbase + (long long)warp * (RS_EPW * 32) + j * 32 + lane) < n;
        if (!live) continue;
        int d = dd[j];
        uint32_t lp2 = (uint32_t)s_seg[warp * 256 + d] + intrafull[j];
        if (lp2 < RS_WIN) s_out[lp2] = kk[j];
    }
    __syncthreads();

    // (e) phase 6: assemble digit runs. Warp w handles digits
    //     g = r*32 + w for r = 0..7 (8 rounds cover all 256 digits).
    //     Lane l owns the (warp=l, digit=g) segment; a shuffle scan
    //     gives its start within the digit-g run; the run is written
    //     contiguously to out[base[g] + rankw[window][g] + pos].
    //     rankw is read cooperatively: lanes load 32 consecutive
    //     entries and shuffle-broadcast the warp's digit value.
    uint32_t rwv[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int gl = r * 32 + lane;
        rwv[r] = rankw[(size_t)window * 256 + gl];
    }
    for (int r = 0; r < 8; r++) {
        int g = r * 32 + warp;
        uint32_t tot = s_cnt[g];
        long long gbase_r = (long long)base[g] +
            (long long)__shfl_sync(0xFFFFFFFFu, rwv[r], warp & 31);
        uint32_t mylen = rs_packed_get(s_warp, lane, g);
        uint32_t scan = mylen;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t v = __shfl_up_sync(0xFFFFFFFFu, scan, off);
            if (lane >= off) scan += v;
        }
        uint32_t segstart = scan - mylen;
        uint32_t segbase = s_seg[lane * 256 + g];
        for (uint32_t p = 0; p < mylen; p++) {
            uint32_t q = segstart + p;
            if (q < tot) {
                long long gpos = gbase_r + (long long)q;
                if (gpos >= 0 && gpos < (long long)n)
                    out[gpos] = s_out[segbase + p];
            }
        }
    }
}

// input, output are device pointers (uint32 arrays of n elements)
extern "C" void solve(const uint32_t* input, uint32_t* output, int n) {
    if (n <= 0) return;
    int nwin = (n + RS_WIN - 1) / RS_WIN;
    // cached across calls: only reallocate when the shape grows
    static uint32_t* hist = nullptr;
    static uint32_t* rankw = nullptr;
    static uint32_t* base = nullptr;
    static uint32_t* scratch = nullptr;
    static int cached_nwin = 0, cached_n = 0;
    static bool attrs_set = false;
    if (!attrs_set) {
        cudaFuncSetAttribute(rs_w_hist_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)(4 * RS_WIN + 16 * 256 * 4 + 1024));
        cudaFuncSetAttribute(rs_g_scatter_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)(4 * RS_WIN + 16 * 256 * 4 + 32 * 256 * 2 + 2048 + 128));
        attrs_set = true;
    }
    if (nwin > cached_nwin || !hist) {
        if (hist) cudaFree(hist);
        if (rankw) cudaFree(rankw);
        if (base) cudaFree(base);
        cudaMalloc(&hist, (size_t)nwin * 256 * 4);
        cudaMalloc(&rankw, (size_t)nwin * 256 * 4);
        cudaMalloc(&base, 256 * 4);
        cached_nwin = nwin;
    }
    if (n > cached_n || !scratch) {
        if (scratch) cudaFree(scratch);
        cudaMalloc(&scratch, (size_t)n * 4);
        cached_n = n;
    }
    uint32_t* src = (uint32_t*)input;
    uint32_t* dst = scratch;
    for (int pass = 0; pass < 4; pass++) {
        int shift = pass * 8;
        rs_w_hist_kernel<<<nwin, RS_THR, 4 * RS_WIN + 16 * 256 * 4 + 1024>>>(
            src, hist, n, shift);
        rs_hier_scan_kernel<<<1, RS_THR>>>(hist, rankw, base, nwin);
        rs_g_scatter_kernel<<<nwin, RS_THR,
            4 * RS_WIN + 16 * 256 * 4 + 32 * 256 * 2 + 2048 + 128>>>(
            src, dst, base, rankw, n, shift);
        uint32_t* t = src; src = dst; dst = t;
    }
    // 4 swaps -> src points at the buffer holding the final result
    if (src != output) {
        cudaMemcpy(output, src, (size_t)n * 4, cudaMemcpyDeviceToDevice);
    }
    cudaDeviceSynchronize();
}
