// Arch-independent implementation: no arch-specific path; compiled for all
// three targets.
#include <cuda_runtime.h>

// Scatter Add (LeetGPU #125, medium): output[index[n]] += src[n, :] for all n
// (torch index_add_ along dim 0). The output buffer arrives UNINITIALIZED —
// the reference zeroes it first, so the solve must zero it too before the
// atomic accumulation.
//
// ROUND-26 RESTRUCTURE — group by destination before scattering.
//
// The shipped form scattered in SOURCE order: 128M atomicAdds whose targets
// are uniformly random over M rows. Phase attribution showed the src read is
// compulsory (512 MB, 74% of the wall on its own) and that the scattered
// WRITE pattern costs 25% of wall and the atomic RMW a further 15%. Sorting
// the source rows by destination first makes consecutive threads hit
// consecutive output rows, which turns the random write into contiguous runs.
//
// Measured at the perf shape (N=1M, D=128, M=50k): 4.7153 -> 3.3629 ms
// (-28.7%), with 0 of 6.4M cells over the 1e-4 + 1e-4*|ref| bar.
//
// The sort is a counting sort over M bins (destinations are in [0, M)):
//   hist   — atomicAdd a per-bin count            0.0407 ms
//   scan   — ONE thread, M serial adds            0.5981 ms
//   place  — atomicAdd a per-bin cursor, emit     0.0572 ms
//            ord[p] = source row, dstrow[p] = its destination
// Total 0.696 ms against 2.107 ms saved by the grouped scatter.
//
// NOTE the scan is deliberately SERIAL. The two-level scan that won -43% on
// hamming-top-k is 6.8x SLOWER here (4.04 ms vs 0.60 ms): that table is 16 MB
// and latency-bound at 13% of the wall, while this one is 200 KB and already
// bandwidth-bound. The trick does not transfer — measure the table size first.
//
// Accumulation ORDER changes, which is safe here: the source already documents
// that fp32 atomic ordering differences are within the 1e-4 tolerance. (This
// is the opposite of a chaotic recurrence, where association is the binding
// constraint — see the kimi-delta-attention verdict.)
//
// Small shapes keep the original two-kernel path: the sort's fixed cost
// (0.696 ms at M=50k, scaling with M) is not worth paying when N*D is small.
__global__ void zero_kernel(float* __restrict__ out, long long total) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) out[i] = 0.0f;
}

__global__ void scatter_kernel(const float* __restrict__ src, const int* __restrict__ index,
                               float* __restrict__ out, int N, int D) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    long long total = (long long)N * D;
    for (; i < total; i += stride) {
        int n = (int)(i / D);
        int d = (int)(i % D);
        atomicAdd(&out[(size_t)index[n] * D + d], src[i]);
    }
}

__global__ void hist_kernel(const int* __restrict__ index, int* __restrict__ cnt, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < N; i += stride) atomicAdd(&cnt[index[i]], 1);
}

__global__ void scan_kernel(int* __restrict__ cnt, int M) {
    if (threadIdx.x == 0) {
        int run = 0;
        for (int i = 0; i < M; i++) {
            int c = cnt[i];
            cnt[i] = run;
            run += c;
        }
    }
}

__global__ void place_kernel(const int* __restrict__ index, int* __restrict__ pos,
                             int* __restrict__ ord, int* __restrict__ dstrow, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < N; i += stride) {
        int p = atomicAdd(&pos[index[i]], 1);
        ord[p] = i;
        dstrow[p] = index[i];
    }
}

// Grouped scatter: consecutive n now map to (near-)consecutive destination
// rows, so the atomicAdd targets form contiguous runs.
__global__ void scatter_grouped_kernel(const float* __restrict__ src,
                                       const int* __restrict__ ord,
                                       const int* __restrict__ dstrow,
                                       float* __restrict__ out, int N, int D) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    long long total = (long long)N * D;
    for (; i < total; i += stride) {
        int n = (int)(i / D);
        int d = (int)(i % D);
        int s = ord[n];
        atomicAdd(&out[(size_t)dstrow[n] * D + d], src[(size_t)s * D + d]);
    }
}

// src, index, output are device pointers
extern "C" void solve(const float* src, const int* index, float* output, int N, int D, int M) {
    long long total = (long long)M * D;
    int zb = (int)((total + 255) / 256);
    if (zb > 2048) zb = 2048;
    long long ntot = (long long)N * D;
    int sb = (int)((ntot + 255) / 256);
    if (sb > 8192) sb = 8192;

    // Grouped path only when the sort can pay for itself: the sort's cost is
    // O(M) plus O(N) and the saving is the scattered-write penalty, which only
    // exists when there are many atomics per destination row.
    static int* cnt = nullptr;
    static int* pos = nullptr;
    static int* ord = nullptr;
    static int* dstrow = nullptr;
    static size_t ccap = 0, ncap = 0;
    bool grouped = (M > 0) && ((double)N / (double)M >= 4.0) && (ntot >= (1LL << 20));
    if (grouped) {
        if (ccap < (size_t)M) {
            if (cnt) cudaFree(cnt);
            if (pos) cudaFree(pos);
            cudaMalloc(&cnt, (size_t)M * sizeof(int));
            cudaMalloc(&pos, (size_t)M * sizeof(int));
            ccap = (size_t)M;
        }
        if (ncap < (size_t)N) {
            if (ord) cudaFree(ord);
            if (dstrow) cudaFree(dstrow);
            cudaMalloc(&ord, (size_t)N * sizeof(int));
            cudaMalloc(&dstrow, (size_t)N * sizeof(int));
            ncap = (size_t)N;
        }
    }

    zero_kernel<<<zb, 256>>>(output, total);
    if (grouped) {
        cudaMemsetAsync(cnt, 0, (size_t)M * sizeof(int), 0);
        hist_kernel<<<sb, 256>>>(index, cnt, N);
        scan_kernel<<<1, 1>>>(cnt, M);
        cudaMemcpyAsync(pos, cnt, (size_t)M * sizeof(int), cudaMemcpyDeviceToDevice, 0);
        place_kernel<<<sb, 256>>>(index, pos, ord, dstrow, N);
        scatter_grouped_kernel<<<sb, 256>>>(src, ord, dstrow, output, N, D);
    } else {
        scatter_kernel<<<sb, 256>>>(src, index, output, N, D);
    }
    cudaDeviceSynchronize();
}
