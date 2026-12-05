// Sorting (LeetGPU #15, hard): ascending fp32, in-place, N up to 1M (perf
// shape 1M = 4 MB). Any algorithm permitted — the fastest house primitive is
// the #36 stable radix: transform fp32 to sortable uint32 (sign-magnitude
// IEEE trick), four 8-bit LSD passes with the match-any stable scatter,
// invert the transform. In-place via a scratch ping-pong.
//
// fp32 -> uint32 order-preserving map (IEEE 754 total order via bits):
//   x >= +0.0f:  bits(x) | 0x80000000   (raise the sign bit -> positives sort
//               above all negatives as unsigned)
//   x <  0.0f:  ~bits(x)                (flip everything -> more-negative
//               floats become smaller unsigned values)
// Inverse: u >= 0x80000000 -> bits = u & 0x7FFFFFFF; else u = ~u.
// (NaN handling: the statement gives no NaN constraint; -0.0f maps to
// 0x7FFFFFFF and +0.0f to 0x80000000 — zeros sort together, -0 before +0,
// matching IEEE sort semantics.)
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

#define S_CHUNK 1024

__global__ void __launch_bounds__(256)
s_f2u_kernel(const float* __restrict__ in, uint32_t* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t b;
    memcpy(&b, &in[i], 4);
    out[i] = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__global__ void __launch_bounds__(256)
s_u2f_kernel(const uint32_t* __restrict__ in, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t u = in[i];
    uint32_t b = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    memcpy(&out[i], &b, 4);
}

// ---- the #36 radix machinery on uint32 ----
__global__ void __launch_bounds__(256)
s_hist_kernel(const uint32_t* __restrict__ keys, uint32_t* __restrict__ hist,
              long long n, int shift) {
    __shared__ uint32_t s_cnt[256];
    long long block = blockIdx.x;
    long long base = block * S_CHUNK;
    long long end = min(base + S_CHUNK, n);
    for (int d = threadIdx.x; d < 256; d += blockDim.x) s_cnt[d] = 0;
    __syncthreads();
    for (long long i = base + threadIdx.x; i < end; i += blockDim.x)
        atomicAdd(&s_cnt[(keys[i] >> shift) & 0xFF], 1);
    __syncthreads();
    uint32_t* out = hist + block * 256;
    for (int d = threadIdx.x; d < 256; d += blockDim.x) out[d] = s_cnt[d];
}

__global__ void __launch_bounds__(256)
s_scan_kernel(const uint32_t* __restrict__ hist, uint32_t* __restrict__ rank,
              uint32_t* __restrict__ base, long long nblocks) {
    int d = threadIdx.x;
    uint32_t tot = 0;
    for (long long b = 0; b < nblocks; b++) tot += hist[b * 256 + d];
    __shared__ uint32_t s_tot[256];
    s_tot[d] = tot;
    __syncthreads();
    if (d == 0) {
        uint32_t r = 0;
        for (int dd = 0; dd < 256; dd++) { base[dd] = r; r += s_tot[dd]; }
    }
    __syncthreads();
    uint32_t run = 0;
    for (long long b = 0; b < nblocks; b++) {
        rank[b * 256 + d] = run;
        run += hist[b * 256 + d];
    }
}

__global__ void __launch_bounds__(1024)
s_scatter_kernel(const uint32_t* __restrict__ keys, uint32_t* __restrict__ out,
                 const uint32_t* __restrict__ base, const uint32_t* __restrict__ rank,
                 long long n, int shift) {
    __shared__ uint32_t s_warp[32][256];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < 32 * 256; i += 1024) s_warp[i / 256][i % 256] = 0;
    __syncthreads();
    long long gidx = (long long)blockIdx.x * S_CHUNK + tid;
    const long long block = blockIdx.x;
    uint32_t k = 0;
    int d = 0;
    bool live = (gidx < n);
    if (live) {
        k = keys[gidx];
        d = (int)((k >> shift) & 0xFF);
    }
    unsigned m = 0;
    if (live) m = __match_any_sync(__activemask(), d);
    uint32_t intra = live ? (uint32_t)__popc(m & ((1u << lane) - 1)) : 0u;
    if (live && lane == __ffs(m) - 1) atomicAdd(&s_warp[warp][d], __popc(m));
    __syncthreads();
    uint32_t wpre = 0;
    if (live) {
        for (int w = 0; w < warp; w++) wpre += s_warp[w][d];
    }
    if (!live) return;
    uint32_t pos = base[d] + rank[block * 256 + d] + wpre + intra;
    out[pos] = k;
}

// data is a device pointer (N floats, sorted in-place ascending)
extern "C" void solve(float* data, int n) {
    long long N = n;
    long long nblocks = (N + S_CHUNK - 1) / S_CHUNK;
    uint32_t* base;
    // sort workspace cached across calls (workspace-caching pattern; at
    // 1.22 ms total the four per-call cudaMalloc/Free pairs — including
    // two 400 MB buffers — are a large fraction)
    static unsigned* u = nullptr;
    static unsigned* tmp = nullptr;
    static unsigned* hist = nullptr;
    static unsigned* rank = nullptr;
    static size_t ucap = 0, hcap = 0;
    if (ucap < (size_t)N * 4) {
        if (u) cudaFree(u);
        if (tmp) cudaFree(tmp);
        cudaMalloc(&u, (size_t)N * 4);
        cudaMalloc(&tmp, (size_t)N * 4);
        ucap = (size_t)N * 4;
    }
    if (hcap < (size_t)nblocks * 256 * 4) {
        if (hist) cudaFree(hist);
        if (rank) cudaFree(rank);
        cudaMalloc(&hist, (size_t)nblocks * 256 * 4);
        cudaMalloc(&rank, (size_t)nblocks * 256 * 4);
        hcap = (size_t)nblocks * 256 * 4;
    }
    cudaMalloc(&base, 256 * 4);
    s_f2u_kernel<<<(unsigned int)((N + 255) / 256), 256>>>(data, u, N);
    uint32_t* src = u;
    uint32_t* dst = tmp;
    for (int pass = 0; pass < 4; pass++) {
        int shift = pass * 8;
        s_hist_kernel<<<(unsigned int)nblocks, 256>>>(src, hist, N, shift);
        s_scan_kernel<<<1, 256>>>(hist, rank, base, nblocks);
        s_scatter_kernel<<<(unsigned int)nblocks, 1024>>>(src, dst, base, rank, N, shift);
        uint32_t* t = src; src = dst; dst = t;
    }
    s_u2f_kernel<<<(unsigned int)((N + 255) / 256), 256>>>(src, data, N);
    cudaDeviceSynchronize();
    cudaFree(base);
}
