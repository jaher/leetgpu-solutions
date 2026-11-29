// Non-Maximum Suppression (LeetGPU #117, hard): greedy score-ordered suppression with
// IoU > threshold; keep[] indexed by ORIGINAL box order, every entry written.
// Perf shape N=16384.
//
// Design: three stages.
//   1. bitonic sort of (score, index) pairs — score descending, index ascending on
//      ties (composite comparator); N padded to a power of two with score = -1 so
//      padding sorts to the end. The bitonic network runs as ceil(log2(Np)) kernel
//      launches over global memory (each launch = one bitonic round, grid-stride;
//      15 rounds for Np = 32768 — launch overhead is microseconds against the
//      suppression sweep).
//   2. suppression sweep — ONE block, 1024 threads, walking the sorted order
//      serially: for each position p, all threads read the suppressed flag (skip if
//      set), then the block cooperatively tests every later box's IoU against the
//      keeper and sets its suppressed flag. The chain is inherently serial; the
//      per-position sweep is the parallel part. Box coordinates stay in global
//      memory (256 KB, L2-resident).
//   3. keep[] = !suppressed, written for every original index (padding never touches
//      real entries).
#include <cuda_runtime.h>

#define NMS_THREADS 1024

__global__ void nms_pad_kernel(const float* __restrict__ scores, ulonglong2* __restrict__ pairs,
                               int N, int Np) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < Np; i += stride) {
        if (i < N) {
            unsigned long long idx = (unsigned long long)i;
            // pack: score bits in the high word, (large idx = late tie order) in low
            unsigned int sb = __float_as_uint(scores[i]);
            pairs[i] = make_ulonglong2(((unsigned long long)sb << 32) | (0xFFFFFFFFull - idx), 0ull);
        } else {
            pairs[i] = make_ulonglong2(0ull, 0ull);  // score bits 0: sorts after all real scores
        }
    }
}

// one bitonic round over the packed keys, descending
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

// suppression sweep: single block, serial over the sorted order. The suppressed
// flags live in a smem BITMASK (N <= 20000 -> 2.5 KB) so per-iteration flag reads
// and sweep writes are smem-cheap; one __syncthreads per iteration (loop end) keeps
// the mask coherent.
__global__ void __launch_bounds__(NMS_THREADS)
nms_suppress_kernel(const float* __restrict__ boxes, const ulonglong2* __restrict__ pairs,
                    int* __restrict__ keep, int N, float iou_threshold) {
    __shared__ unsigned int s_mask[(20000 + 31) / 32];
    int tid = threadIdx.x;
    for (int i = tid; i < (N + 31) / 32; i += NMS_THREADS) s_mask[i] = 0u;
    __syncthreads();
    for (int p = 0; p < N; p++) {
        int keeper = (int)(0xFFFFFFFFull - (pairs[p].x & 0xFFFFFFFFull));
        int is_sup = (s_mask[keeper >> 5] >> (keeper & 31)) & 1;
        if (!is_sup) {
            if (tid == 0) keep[keeper] = 1;
            const float* kb = boxes + (size_t)keeper * 4;
            float kx1 = kb[0], ky1 = kb[1], kx2 = kb[2], ky2 = kb[3];
            float karea = (kx2 - kx1) * (ky2 - ky1);
            for (int q = p + 1 + tid; q < N; q += NMS_THREADS) {
                int cand = (int)(0xFFFFFFFFull - (pairs[q].x & 0xFFFFFFFFull));
                int already = (s_mask[cand >> 5] >> (cand & 31)) & 1;
                if (!already) {
                    const float* cb = boxes + (size_t)cand * 4;
                    float w = fminf(kx2, cb[2]) - fmaxf(kx1, cb[0]);
                    float h = fminf(ky2, cb[3]) - fmaxf(ky1, cb[1]);
                    if (w > 0.0f && h > 0.0f) {
                        float inter = w * h;
                        float carea = (cb[2] - cb[0]) * (cb[3] - cb[1]);
                        float iou = inter / (karea + carea - inter);
                        if (iou > iou_threshold)
                            atomicOr(&s_mask[cand >> 5], 1u << (cand & 31));
                    }
                }
            }
        }
        __syncthreads();
    }
}

// boxes, scores, keep are device pointers
extern "C" void solve(const float* boxes, const float* scores, int* keep, int N,
                      float iou_threshold) {
    int Np = 1;
    while (Np < N) Np <<= 1;
    ulonglong2* pairs;
    cudaMalloc(&pairs, (size_t)Np * sizeof(ulonglong2));
    cudaMemsetAsync(keep, 0, (size_t)N * 4);
    nms_pad_kernel<<<(Np + 255) / 256, 256>>>(scores, pairs, N, Np);
    for (int k = 2; k <= Np; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            nms_bitonic_round<<<(Np + 255) / 256, 256>>>(pairs, Np, j, k);
        }
    }
    nms_suppress_kernel<<<1, NMS_THREADS>>>(boxes, pairs, keep, N, iou_threshold);
    cudaDeviceSynchronize();
    cudaFree(pairs);
}
