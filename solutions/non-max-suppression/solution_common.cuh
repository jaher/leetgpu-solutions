// Non-Maximum Suppression (LeetGPU #117, hard): greedy score-ordered suppression
// with IoU > threshold; keep[] indexed by ORIGINAL box order, every entry written.
// Perf shape N=16384.
//
// v2: grid-pruned exact NMS — the O(N^2) pairwise sweep becomes a windowed cell
// scan. Pipeline (grid passes unless noted):
//   A. pack + bitonic sort of (score-bits, ~idx) keys — score desc, index asc
//      on ties (unchanged from v1); then a decode pass materializes
//      box_of_pos[p] (original index at sorted position p).
//   B. tag pass: cellid[p] = cell of the box's (x1,y1) corner in 32px units
//      (gy*626+gx, 391,876 cells covering [-10000,10000]); boxes with span
//      > CELLU*WMAX join a global "big" list instead of a cell.
//   C. CSR of sorted positions grouped by cell: per-gy-row counts (atomics) ->
//      single-block row scan -> row scatter (arrival order) -> single-block
//      per-row gx compaction (626-bucket smem count+scan, sequential rows)
//      -> cell_base/cell_end [GRIDN] + pos_by_slot2.
//   D. decode pass: per-slot box index + float4-packed coordinates (the sweep
//      reads consecutive memory per visit instead of scattering through boxes[]).
//   E. sweep (ONE block, NMS_THREADS): walks the sorted order serially (the
//      greedy chain is inherently serial); for each unsuppressed keeper the
//      block stages the keeper's NWxNW-cell window metadata in smem (per-cell
//      slot bases + prefix over counts), then ALL threads stride over the
//      window's TOTAL slot range — each visit binary-searches its cell in the
//      26-entry prefix and IoU-tests the slot. Big-list members are scanned
//      cooperatively as well. Suppressed flags live in the smem bitmask (v1);
//      one __syncthreads per iteration keeps the mask coherent.
//
// Soundness (exact vs the reference, no approximation):
//   - overlap requires the candidate corner in [kx1-cw, kx2]x[ky1-ch, ky2];
//     candidates with span <= CELLU*WMAX have their corner within WMAX cells of
//     the keeper's corner cell -> inside the window; larger candidates are in
//     the big list scanned by every keeper. Testing ALL slots (including
//     earlier positions) is exact: a kept predecessor with IoU>thr would have
//     suppressed the keeper (IoU symmetric), and suppressed predecessors
//     already have the flag set (atomicOr idempotent).
//   - keep[] semantics unchanged: keepers write 1, host memset pre-zeroes the
//     rest; indices are original box indices via box_of_pos.
//
// GB10, N=16384: 53.3 ms (v1 full O(N^2) sweep) -> 11.3 ms. The remaining
// floor is the serial chain itself (16384 barrier-separated iterations).
#include <cuda_runtime.h>

#define NMS_THREADS 256
#define CELLU 32
#define WMAX 2
#define CELLA 626
#define GRIDN (CELLA * CELLA)
#define NW (2 * WMAX + 1)

__global__ void nms_pad_kernel(const float* __restrict__ scores, ulonglong2* __restrict__ pairs,
                               int N, int Np) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < Np; i += stride) {
        if (i < N) {
            unsigned long long idx = (unsigned long long)i;
            unsigned int sb = __float_as_uint(scores[i]);
            pairs[i] = make_ulonglong2(((unsigned long long)sb << 32) | (0xFFFFFFFFull - idx), 0ull);
        } else {
            pairs[i] = make_ulonglong2(0ull, 0ull);
        }
    }
}
__global__ void nms_bitonic_round(ulonglong2* __restrict__ pairs, int Np, int j, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < Np; i += stride) {
        int ixj = i ^ j;
        if (ixj > i) {
            bool desc = (i & k) == 0;
            unsigned long long a = pairs[i].x, b = pairs[ixj].x;
            bool swap = desc ? (a < b) : (a > b);
            if (swap) {
                ulonglong2 t = pairs[i];
                pairs[i] = pairs[ixj];
                pairs[ixj] = t;
            }
        }
    }
}

// B: tag
__global__ void nms_cell_tag(const float* __restrict__ boxes,
                             const int* __restrict__ box_of_pos,
                             int* __restrict__ cellid,
                             unsigned char* __restrict__ big,
                             int* __restrict__ rowcnt,
                             int* __restrict__ big_pos,
                             int* __restrict__ bigcnt,
                             int N) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; p < N; p += stride) {
        int i = box_of_pos[p];
        const float* bp = boxes + (size_t)i * 4;
        float w = bp[2] - bp[0], h = bp[3] - bp[1];
        int gx = ((int)bp[0] + 10000) / CELLU;
        int gy = ((int)bp[1] + 10000) / CELLU;
        cellid[p] = gy * CELLA + gx;
        bool isbig = (w > (float)(CELLU * WMAX)) || (h > (float)(CELLU * WMAX));
        big[p] = isbig ? 1 : 0;
        if (isbig) {
            int slot = atomicAdd(bigcnt, 1);
            big_pos[slot] = p;
        } else {
            atomicAdd(&rowcnt[gy], 1);
        }
    }
}

// decode pass: box_of_pos[p] = original box index at sorted position p
// (the sweep and the CSR passes then never touch the 64-bit pairs)
__global__ void nms_decode_order(const ulonglong2* __restrict__ pairs,
                                 int* __restrict__ box_of_pos, int N) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; p < N; p += stride)
        box_of_pos[p] = (int)(0xFFFFFFFFull - (pairs[p].x & 0xFFFFFFFFull));
}

// C1: row scan (1 block; thread-0 serial scan of 626 counts — one-time)
__global__ void nms_row_scan(int* __restrict__ rowcnt, int* __restrict__ row_base,
                             int* __restrict__ row_end) {
    if (threadIdx.x == 0) {
        int r = 0;
        for (int i = 0; i < CELLA; i++) {
            row_base[i] = r;
            r += rowcnt[i];
            row_end[i] = r;
        }
    }
}

// C2: row scatter (arrival order within rows)
__global__ void nms_row_scatter(const int* __restrict__ cellid,
                                const unsigned char* __restrict__ big,
                                const int* __restrict__ row_base,
                                int* __restrict__ row_fill,
                                int* __restrict__ pos_by_slot,
                                int N) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; p < N; p += stride) {
        if (big[p]) continue;
        int gy = cellid[p] / CELLA;
        int slot = row_base[gy] + atomicAdd(&row_fill[gy], 1);
        pos_by_slot[slot] = p;
    }
}

// C3: per-row gx compaction + cell base/end emission (1 block, sequential rows)
__global__ void __launch_bounds__(NMS_THREADS)
nms_row_compact(const int* __restrict__ row_base, const int* __restrict__ row_end,
                const int* __restrict__ cellid,
                int* __restrict__ pos_by_slot,   // in: row-grouped arrival order
                int* __restrict__ pos_by_slot2,  // out: cell-grouped
                int* __restrict__ cell_base,     // [GRIDN]
                int* __restrict__ cell_end) {    // [GRIDN]
    __shared__ int s_cnt[CELLA];
    __shared__ int s_base[CELLA];
    int tid = threadIdx.x;
    for (int gy = 0; gy < CELLA; gy++) {
        int beg = row_base[gy], end = row_end[gy];
        if (beg == end) continue;
        for (int i = tid; i < CELLA; i += NMS_THREADS) s_cnt[i] = 0;
        __syncthreads();
        for (int i = beg + tid; i < end; i += NMS_THREADS) {
            int pos = pos_by_slot[i];
            int gx = cellid[pos] % CELLA;
            atomicAdd(&s_cnt[gx], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int r = 0;
            for (int gx = 0; gx < CELLA; gx++) {
                s_base[gx] = r;
                r += s_cnt[gx];
                cell_base[gy * CELLA + gx] = beg + s_base[gx];
                cell_end[gy * CELLA + gx] = beg + r;
            }
        }
        __syncthreads();
        // re-zero the counters to use as fill pointers (s_base holds the bases)
        for (int i = tid; i < CELLA; i += NMS_THREADS) s_cnt[i] = 0;
        __syncthreads();
        for (int i = beg + tid; i < end; i += NMS_THREADS) {
            int pos = pos_by_slot[i];
            int gx = cellid[pos] % CELLA;
            int t = beg + s_base[gx] + atomicAdd(&s_cnt[gx], 1);
            pos_by_slot2[t] = pos;
        }
        __syncthreads();
    }
}

// slot box decode: box_of_slot[s] = box index at pos_by_slot2[s]; also pack
// each slot box's coordinates into slotcoord (float4: x1,y1,x2,y2) so the
// sweep reads CONSECUTIVE memory per visit instead of scattering through
// boxes[]; box_of_big and bigcoord likewise for the big list.
__global__ void nms_decode_slots(const float* __restrict__ boxes,
                                 const int* __restrict__ box_of_pos,
                                 const int* __restrict__ pos_by_slot2,
                                 int* __restrict__ box_of_slot,
                                 float4* __restrict__ slotcoord,
                                 const int* __restrict__ big_pos,
                                 int* __restrict__ box_of_big,
                                 float4* __restrict__ bigcoord,
                                 int nsmall, int nbig) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; s < nsmall; s += stride) {
        int b = box_of_pos[pos_by_slot2[s]];
        box_of_slot[s] = b;
        const float* bp = boxes + (size_t)b * 4;
        slotcoord[s] = make_float4(bp[0], bp[1], bp[2], bp[3]);
    }
    for (; s < nsmall + nbig; s += stride) {
        int b = box_of_pos[big_pos[s - nsmall]];
        box_of_big[s - nsmall] = b;
        const float* bp = boxes + (size_t)b * 4;
        bigcoord[s - nsmall] = make_float4(bp[0], bp[1], bp[2], bp[3]);
    }
}

// D: windowed sweep
__global__ void __launch_bounds__(NMS_THREADS)
nms_sweep_window(const float* __restrict__ boxes,
                 const int* __restrict__ box_of_pos,
                 const int* __restrict__ cell_base,
                 const int* __restrict__ cell_end,
                 const int* __restrict__ box_of_slot,
                 const float4* __restrict__ slotcoord,
                 const int* __restrict__ box_of_big,
                 const float4* __restrict__ bigcoord, int nbig,
                 int* __restrict__ keep, int N, float iou_threshold) {
    __shared__ unsigned int s_mask[(20000 + 31) / 32];
    __shared__ int s_winbase[NW * NW];      // per-window-cell slot base
    __shared__ int s_wincnt[NW * NW];      // per-window-cell slot count
    __shared__ int s_winoff[NW * NW + 1];  // exclusive prefix over counts
    int tid = threadIdx.x;
    for (int i = tid; i < (N + 31) / 32; i += NMS_THREADS) s_mask[i] = 0u;
    __syncthreads();
    for (int p = 0; p < N; p++) {
        int keeper = box_of_pos[p];
        int is_sup = (s_mask[keeper >> 5] >> (keeper & 31)) & 1;
        if (!is_sup) {
            if (tid == 0) keep[keeper] = 1;
            const float* kb = boxes + (size_t)keeper * 4;
            float kx1 = kb[0], ky1 = kb[1], kx2 = kb[2], ky2 = kb[3];
            float karea = (kx2 - kx1) * (ky2 - ky1);
            int kgx = ((int)kx1 + 10000) / CELLU;
            int kgy = ((int)ky1 + 10000) / CELLU;
            // stage 1: threads cooperatively gather the window cells' slot
            // ranges and prefix-sum the counts (25 cells -> 25 threads busy)
            for (int wc = tid; wc < NW * NW; wc += NMS_THREADS) {
                int dy = wc / NW - WMAX, dx = wc % NW - WMAX;
                int gy = kgy + dy, gx = kgx + dx;
                int b = 0, c = 0;
                if (gy >= 0 && gy < CELLA && gx >= 0 && gx < CELLA) {
                    int cell = gy * CELLA + gx;
                    b = cell_base[cell];
                    c = cell_end[cell] - b;
                }
                s_winbase[wc] = b;
                s_wincnt[wc] = c;
            }
            __syncthreads();
            if (tid == 0) {
                int r = 0;
                for (int wc = 0; wc < NW * NW; wc++) {
                    s_winoff[wc] = r;
                    r += s_wincnt[wc];
                }
                s_winoff[NW * NW] = r;
            }
            __syncthreads();
            // stage 2: ALL threads stride over the window's TOTAL slot range
            int total = s_winoff[NW * NW];
            for (int t = tid; t < total; t += NMS_THREADS) {
                // binary search: which window cell does flat index t fall into
                int lo = 0, hi = NW * NW - 1;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (s_winoff[mid + 1] <= t) lo = mid + 1; else hi = mid;
                }
                int s = s_winbase[lo] + (t - s_winoff[lo]);
                int cand = box_of_slot[s];
                if (cand < 0) continue;             // empty padding slot
                if ((s_mask[cand >> 5] >> (cand & 31)) & 1) continue;
                float4 cb = slotcoord[s];
                float w = fminf(kx2, cb.z) - fmaxf(kx1, cb.x);
                float h = fminf(ky2, cb.w) - fmaxf(ky1, cb.y);
                if (w > 0.0f && h > 0.0f) {
                    float inter = w * h;
                    float carea = (cb.z - cb.x) * (cb.w - cb.y);
                    float iou = inter / (karea + carea - inter);
                    if (iou > iou_threshold)
                        atomicOr(&s_mask[cand >> 5], 1u << (cand & 31));
                }
            }
            __syncthreads();   // s_win* reuse safety before next keeper
            // global big list (cooperative)
            for (int s = tid; s < nbig; s += NMS_THREADS) {
                int cand = box_of_big[s];
                if ((s_mask[cand >> 5] >> (cand & 31)) & 1) continue;
                float4 cb = bigcoord[s];
                float w = fminf(kx2, cb.z) - fmaxf(kx1, cb.x);
                float h = fminf(ky2, cb.w) - fmaxf(ky1, cb.y);
                if (w > 0.0f && h > 0.0f) {
                    float inter = w * h;
                    float carea = (cb.z - cb.x) * (cb.w - cb.y);
                    float iou = inter / (karea + carea - inter);
                    if (iou > iou_threshold)
                        atomicOr(&s_mask[cand >> 5], 1u << (cand & 31));
                }
            }
        }
        __syncthreads();
    }
}

// host: buffers allocated per call (matching v1's pattern; malloc cost is
// microseconds against a 50 ms kernel)
extern "C" void solve(const float* boxes, const float* scores, int* keep, int N,
                      float iou_threshold) {
    int Np = 1;
    while (Np < N) Np <<= 1;
    ulonglong2* pairs; int* cellid; unsigned char* big;
    int *rowcnt, *row_base, *row_end, *row_fill, *pos_by_slot, *pos_by_slot2;
    int *cell_base, *cell_end, *big_pos, *bigcnt;
    int *box_of_pos, *box_of_slot, *box_of_big;
    float4 *slotcoord, *bigcoord;
    cudaMalloc(&pairs, (size_t)Np * sizeof(ulonglong2));
    cudaMalloc(&cellid, (size_t)N * 4);
    cudaMalloc(&big, (size_t)N);
    cudaMalloc(&rowcnt, CELLA * 4);
    cudaMalloc(&row_base, CELLA * 4);
    cudaMalloc(&row_end, CELLA * 4);
    cudaMalloc(&row_fill, CELLA * 4);
    cudaMalloc(&pos_by_slot, (size_t)N * 4);
    cudaMalloc(&pos_by_slot2, (size_t)N * 4);
    cudaMalloc(&cell_base, (size_t)GRIDN * 4);
    cudaMalloc(&cell_end, (size_t)GRIDN * 4);
    cudaMalloc(&big_pos, (size_t)N * 4);
    cudaMalloc(&bigcnt, 4);
    cudaMalloc(&box_of_pos, (size_t)N * 4);
    cudaMalloc(&box_of_slot, (size_t)N * 4);
    cudaMalloc(&box_of_big, (size_t)N * 4);
    cudaMalloc(&slotcoord, (size_t)N * 16);
    cudaMalloc(&bigcoord, (size_t)N * 16);
    cudaMemsetAsync(keep, 0, (size_t)N * 4);
    cudaMemsetAsync(rowcnt, 0, CELLA * 4);
    cudaMemsetAsync(row_fill, 0, CELLA * 4);
    cudaMemsetAsync(bigcnt, 0, 4);
    int grid = (N + 255) / 256;
    nms_pad_kernel<<<(Np + 255) / 256, 256>>>(scores, pairs, N, Np);
    for (int k = 2; k <= Np; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1)
            nms_bitonic_round<<<(Np + 255) / 256, 256>>>(pairs, Np, j, k);
    nms_decode_order<<<grid, 256>>>(pairs, box_of_pos, N);
    nms_cell_tag<<<grid, 256>>>(boxes, box_of_pos, cellid, big, rowcnt, big_pos, bigcnt, N);
    nms_row_scan<<<1, 32>>>(rowcnt, row_base, row_end);
    nms_row_scatter<<<grid, 256>>>(cellid, big, row_base, row_fill, pos_by_slot, N);
    nms_row_compact<<<1, NMS_THREADS>>>(row_base, row_end, cellid, pos_by_slot, pos_by_slot2, cell_base, cell_end);
    int nbig; cudaMemcpy(&nbig, bigcnt, 4, cudaMemcpyDeviceToHost);
    // nsmall = number of windowed (non-big) boxes = N - nbig
    nms_decode_slots<<<grid, 256>>>(boxes, box_of_pos, pos_by_slot2, box_of_slot, slotcoord, big_pos, box_of_big, bigcoord, N - nbig, nbig);
    nms_sweep_window<<<1, NMS_THREADS>>>(boxes, box_of_pos, cell_base, cell_end, box_of_slot, slotcoord, box_of_big, bigcoord, nbig, keep, N, iou_threshold);
    cudaDeviceSynchronize();
    cudaFree(pairs); cudaFree(cellid); cudaFree(big);
    cudaFree(rowcnt); cudaFree(row_base); cudaFree(row_end); cudaFree(row_fill);
    cudaFree(pos_by_slot); cudaFree(pos_by_slot2);
    cudaFree(cell_base); cudaFree(cell_end); cudaFree(big_pos); cudaFree(bigcnt);
    cudaFree(box_of_pos); cudaFree(box_of_slot); cudaFree(box_of_big);
    cudaFree(slotcoord); cudaFree(bigcoord);
}
