// Flash decoding attention (LeetGPU #141, hard): T decode queries attend to an
// S-long KV cache (S up to 131072). Split-KV: each (query, head, KV-chunk) block
// runs an online-softmax partial (m, L, acc[D]); a merge kernel combines the
// partials per (query, head) with the standard (m, L, acc) rescale. The score
// matrix is never materialized. Perf shape T=1, S=65536, H=32, D=128 — 0.54
// GFLOP, 67 MB of KV streamed once.
//
// Design:
//   1. fd_partial: grid (chunks, T·H); block = 256 threads (8 warps), one warp
//      per cache row group... simplest correct shape: each block covers CHUNK
//      cache rows; rows striped across 8 warps, each warp loops its rows; scores
//      via warp-shuffle dot (D ≤ 256 = 8/lane); online (m, L) per warp, then
//      per-warp acc over D... D-wide acc per WARP needs the feature partition:
//      lane owns features c = lane + j·32 (D/32 slots ≤ 8). Per row: warp
//      computes score (butterfly), then accumulates e·V into its feature slots.
//      BUT different rows have different scores — feature-partitioned lanes
//      accumulating ALL rows works (each lane iterates all its rows, all features
//      of its subset). Score per row must be broadcast: computed by ONE designated
//      configuration — all lanes compute the same row's dot redundantly? D-fold
//      dot per lane = D FMAs × 32 lanes = 32x redundant. Better: lane-per-dim
//      partial + butterfly = one dot per row in 8 shuffles; every lane ends with
//      the same score. Then e·V accumulate per lane over its feature subset.
//      Per CHUNK: online max over rows requires two passes (max pass, then
//      exp-accumulate pass) — store per-row scores in smem (CHUNK floats), one
//      sync, then accumulate. CHUNK = 2048 rows → 8KB smem. Grid chunks =
//      ceil(S / CHUNK).
//   2. fd_merge: one block per (t, h): reads nchunks (m, L) partials, rescales
//      the chunk accs into the final output. acc is (nchunks × D) in HBM —
//      merge streams nchunks × D floats per (t, h). With CHUNK=2048, nchunks=32
//      at the perf shape: 32×128 floats = 16KB per (t,h) — trivial.
#include <cuda_runtime.h>
#include <math_constants.h>

#define FD_CHUNK 2048            // cache rows per partial block
#define FD_THREADS 256           // 8 warps

// 1. per-(chunk, t·h) partial (m, L, acc[D])
__global__ void __launch_bounds__(FD_THREADS)
fd_partial(const float* __restrict__ Q, const float* __restrict__ K,
           const float* __restrict__ V, float* __restrict__ pm,
           float* __restrict__ pl, float* __restrict__ pacc,
           int T, int S, int H, int D, float scale) {
    const int chunk = blockIdx.x;
    const int th = blockIdx.y;                  // t*H + h
    const int t = th / H, h = th % H;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int start = chunk * FD_CHUNK;
    const int end = min(start + FD_CHUNK, S);
    const int rows = end - start;
    if (rows <= 0) {                            // block-uniform early out (whole block)
        if (tid == 0) { pm[chunk * T * H + th] = -CUDART_INF_F; pl[chunk * T * H + th] = 0.f; }
        return;
    }
    const float* q = Q + ((size_t)t * H + h) * D;
    extern __shared__ float sm[];               // per-row scores [rows] + red[256]
    float* s_sc = sm;
    float* s_red = sm + FD_CHUNK;
    // pass 1: scores — row r handled by warp r%8, lanes compute the D-dot
    // cooperatively (lane-strided dims, butterfly reduce), lane 0 writes
    for (int r = warp; r < rows; r += 8) {
        const float* kr = K + (((size_t)(start + r)) * H + h) * D;
        float part = 0.f;
        for (int c = lane; c < D; c += 32) part += q[c] * kr[c];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            part += __shfl_xor_sync(0xffffffffu, part, off);
        if (lane == 0) s_sc[r] = part * scale;
    }
    __syncthreads();
    // block max
    float mx = -CUDART_INF_F;
    for (int r = tid; r < rows; r += FD_THREADS) mx = fmaxf(mx, s_sc[r]);
    s_red[tid] = mx;
    __syncthreads();
    for (int off = FD_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
    }
    mx = s_red[0];
    // pass 2: every lane accumulates ALL rows for its feature subset
    // c = j·32 + lane (each feature written by exactly one lane — warp-striped
    // rows would make all 8 warps write the same dst[c]); scores broadcast
    // from smem. lsum is identical on all lanes — only lane 0 feeds the reduce
    // (a full block sum of 256 equal values would be 32x too large).
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) acc[j] = 0.f;
    float lsum = 0.f;
    for (int r = 0; r < rows; r++) {
        float e = __expf(s_sc[r] - mx);
        lsum += e;
        const float* vr = V + (((size_t)(start + r)) * H + h) * D;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int c = j * 32 + lane;
            if (c < D) acc[j] += e * vr[c];
        }
    }
    s_red[tid] = (tid == 0) ? lsum : 0.f;
    __syncthreads();
    for (int off = FD_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    float L = s_red[0];
    // write partials: acc laid out (chunk, th, D)
    float* dst = pacc + ((size_t)chunk * T * H + th) * D;
    for (int j = 0; j < 8; j++) {
        int c = j * 32 + lane;
        if (c < D) dst[c] = acc[j];
    }
    if (tid == 0) {
        pm[chunk * T * H + th] = mx;
        pl[chunk * T * H + th] = L;
    }
    // acc values are at the CHUNK's own max scale — merge rescales
}

// 2. merge: one block per (t·h), 256 threads
__global__ void __launch_bounds__(FD_THREADS)
fd_merge(const float* __restrict__ pm, const float* __restrict__ pl,
         const float* __restrict__ pacc, float* __restrict__ out,
         int T, int S, int H, int D, int nchunks) {
    const int th = blockIdx.x;
    const int tid = threadIdx.x;
    extern __shared__ float sm[];               // [m 256][l 256][red 256]
    float* s_m = sm;
    float* s_l = sm + FD_THREADS;
    float* s_red = sm + 2 * FD_THREADS;
    // load chunk (m, L) pairs strided
    for (int c = tid; c < nchunks; c += FD_THREADS) {
        s_m[c] = pm[c * T * H + th];
        s_l[c] = pl[c * T * H + th];
    }
    __syncthreads();
    // global max
    float mx = -CUDART_INF_F;
    for (int c = tid; c < nchunks; c += FD_THREADS) mx = fmaxf(mx, s_m[c]);
    s_red[tid] = mx;
    __syncthreads();
    for (int off = FD_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
    }
    mx = s_red[0];
    // rescaled acc accumulate per feature
    for (int c = tid; c < D; c += FD_THREADS) {
        float acc = 0.f, L = 0.f;
        for (int ck = 0; ck < nchunks; ck++) {
            float m = s_m[ck], l = s_l[ck];
            if (m == -CUDART_INF_F) continue;
            float r = __expf(m - mx);
            acc += pacc[((size_t)ck * T * H + th) * D + c] * r;
            L += l * r;
        }
        out[(size_t)th * D + c] = acc / L;
    }
}

// Q, K, V, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int T, int S,
                      int H, int D) {
    int nchunks = (S + FD_CHUNK - 1) / FD_CHUNK;
    float scale = rsqrtf((float)D);
    float *d_pm, *d_pl, *d_pacc;
    cudaMalloc(&d_pm, (size_t)nchunks * T * H * 4);
    cudaMalloc(&d_pl, (size_t)nchunks * T * H * 4);
    cudaMalloc(&d_pacc, (size_t)nchunks * T * H * D * 4);
    dim3 g1(nchunks, T * H);
    size_t smem1 = (FD_CHUNK + FD_THREADS) * 4;
    fd_partial<<<g1, FD_THREADS, smem1>>>(Q, K, V, d_pm, d_pl, d_pacc, T, S, H, D, scale);
    size_t smem2 = 3 * FD_THREADS * 4;
    fd_merge<<<T * H, FD_THREADS, smem2>>>(d_pm, d_pl, d_pacc, output, T, S, H, D, nchunks);
    cudaDeviceSynchronize();
    cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_pacc);
}
