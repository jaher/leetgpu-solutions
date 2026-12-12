// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Varlen Causal Attention (LeetGPU #102): packed variable-length
// sequences. Q/K/V (T, d); cu_seqlens (S+1) gives sequence boundaries.
// Query at global index i (sequence s, local position p = i - cu[s])
// attends to keys cu[s] .. cu[s]+p. Standard softmax per row.
// output (T, d). tol 1e-4.
// Perf: T=8192, S=32, d=64 (lengths 128..384).
//
// Design: warp per query row, online softmax (FlashAttention-style, no
// rescale skip — every key contributes). Lane owns d/32 accumulator
// floats. Sequence bounds found per row by binary search over the
// cu_seqlens (staged in smem once per block).
#define WARP 32

// ROUND-26: templated on DL = elements per lane, so qv[] and acc[] are
// compile-time-sized and stay in REGISTERS. With `dl` a runtime value the
// compiler could not prove the array bounds and put both arrays in a 128-byte
// stack frame (ptxas: "128 bytes stack frame" on the runtime-dl version,
// "0 bytes stack frame, 31 registers" on the templated one) — every access to
// qv[t] and acc[t] inside the key loop was then a local-memory round-trip.
// Measured at the perf shape (T=8192 d=64 S=32, 32 sequences of 256):
// 0.5117 ms -> 0.2914 ms, -43.0%.
template <int DL>
__global__ void __launch_bounds__(256)
varlen_attn_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                   const float* __restrict__ V, const int* __restrict__ cu,
                   float* __restrict__ output, int T, int d, int S) {
    extern __shared__ int s_cu[];  // S+1 ints
    for (int j = threadIdx.x; j <= S; j += blockDim.x) s_cu[j] = cu[j];
    __syncthreads();

    int block_rows = blockDim.x / WARP;
    int warp = threadIdx.x / WARP;
    int lane = threadIdx.x % WARP;
    int row = blockIdx.x * block_rows + warp;
    if (row >= T) return;

    // find sequence: s_cu[s] <= row < s_cu[s+1]
    int lo = 0, hi = S;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (s_cu[mid] <= row)
            lo = mid;
        else
            hi = mid - 1;
    }
    int s = lo;
    int seq_start = s_cu[s];
    int seq_end = s_cu[s + 1];
    int pos = row - seq_start;   // local position
    int nkeys = pos + 1;         // keys seq_start..seq_start+pos

    float qv[DL];
    const float* qrow = Q + (size_t)row * d;
    for (int t = 0; t < DL; t++) {
        int idx = lane * DL + t;
        qv[t] = (idx < d) ? qrow[idx] : 0.0f;
    }

    float m = -INFINITY;
    float sum = 0.0f;
    float acc[DL];
    for (int t = 0; t < DL; t++) acc[t] = 0.0f;

    float inv_scale = rsqrtf((float)d);
    const float* Kseq = K + (size_t)seq_start * d;
    const float* Vseq = V + (size_t)seq_start * d;

    for (int j = 0; j < nkeys; j++) {
        const float* krow = Kseq + (size_t)j * d;
        const float* vrow = Vseq + (size_t)j * d;
        float part = 0.0f;
        for (int t = 0; t < DL; t++) {
            int idx = lane * DL + t;
            if (idx < d) part += qv[t] * krow[idx];
        }
        for (int off = 16; off > 0; off >>= 1)
            part += __shfl_down_sync(0xffffffffu, part, off);
        float score = __shfl_sync(0xffffffffu, part, 0) * inv_scale;
        float m2 = fmaxf(m, score);
        float w_new = expf(score - m2);
        float scale_old = (m == -INFINITY) ? 0.0f : expf(m - m2);
        sum = sum * scale_old + w_new;
        for (int t = 0; t < DL; t++) {
            int idx = lane * DL + t;
            if (idx < d) acc[t] = acc[t] * scale_old + w_new * vrow[idx];
        }
        m = m2;
    }
    float inv = 1.0f / sum;
    float* orow = output + (size_t)row * d;
    for (int t = 0; t < DL; t++) {
        int idx = lane * DL + t;
        if (idx < d) orow[idx] = acc[t] * inv;
    }
}

// Q, K, V, cu_seqlens, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, const int* cu_seqlens,
                      float* output, int T, int d, int S) {
    int rows_per_block = 8;
    size_t smem = (size_t)(S + 1) * sizeof(int);
    unsigned grid = (T + rows_per_block - 1) / rows_per_block;
    // DL = ceil(d/32), the elements per lane. d <= 512 is the documented
    // support, so DL <= 16; the perf shape (d=64) takes DL=2.
    int dl = (d + 31) / 32;
    if (dl < 1) dl = 1;
    if (dl > 16) dl = 16;
    switch (dl) {
        case 1:  varlen_attn_kernel<1><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
        case 2:  varlen_attn_kernel<2><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
        case 3:  varlen_attn_kernel<3><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
        case 4:  varlen_attn_kernel<4><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
        case 5:  varlen_attn_kernel<5><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
        case 6:  varlen_attn_kernel<6><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
        case 7:  varlen_attn_kernel<7><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
        case 8:  varlen_attn_kernel<8><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
        case 9:  varlen_attn_kernel<9><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
        case 10: varlen_attn_kernel<10><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
        case 11: varlen_attn_kernel<11><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
        case 12: varlen_attn_kernel<12><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
        case 13: varlen_attn_kernel<13><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
        case 14: varlen_attn_kernel<14><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
        case 15: varlen_attn_kernel<15><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
        default: varlen_attn_kernel<16><<<grid, rows_per_block * WARP, smem>>>(Q, K, V, cu_seqlens, output, T, d, S); break;
    }
    cudaDeviceSynchronize();
}
