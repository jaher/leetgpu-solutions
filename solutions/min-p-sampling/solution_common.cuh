// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Min-P Sampling (LeetGPU #104): per row, e = exp(logits - max(logits));
// keep entries with e >= min_p; probs = masked_e / sum(masked_e).
// logits (B,V) fp32; masked-out entries are ZERO in the output.
// tol 1e-5. Perf: B=64, V=128000.
//
// Design: one block per row, three passes (max, masked-exp + sum,
// normalize) — the row is too big for smem (V=128000 x 4B = 512KB), so
// the exp values round-trip through the output buffer. float4-vectorized
// passes with 512 threads/block: 0.675 ms = 243 GB/s effective (89% of
// the 273 GB/s peak counting the 165MB 3-pass traffic). T59 note: rows
// have stride V (both the logits read and the exp round-trip through the
// output buffer), so for V % 4 != 0 every row base is misaligned and
// float4 row loads would fault — the scalar kernel is an ALIGNMENT
// FALLBACK (same class as a misaligned-range subarray sum), not an
// all-or-nothing downgrade: the perf shape V=128000 always takes the
// float4 path.
#define BLOCK 512

__global__ void minp_f4_kernel(const float* __restrict__ logits, float* __restrict__ probs,
                               float min_p, int V) {
    int b = blockIdx.x;
    const float4* row4 = (const float4*)(logits + (size_t)b * V);
    float4* out4 = (float4*)(probs + (size_t)b * V);
    int V4 = V / 4;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    // pass 1: max
    float4 lmax4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    for (int v = tid; v < V4; v += nt) {
        float4 r = row4[v];
        lmax4.x = fmaxf(lmax4.x, r.x);
        lmax4.y = fmaxf(lmax4.y, r.y);
        lmax4.z = fmaxf(lmax4.z, r.z);
        lmax4.w = fmaxf(lmax4.w, r.w);
    }
    float lmax = fmaxf(fmaxf(lmax4.x, lmax4.y), fmaxf(lmax4.z, lmax4.w));
    for (int off = 16; off > 0; off >>= 1)
        lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, off));
    __shared__ float warp_red[32];
    int warp = tid / 32, lane = tid & 31;
    if (lane == 0) warp_red[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        for (int w = 0; w < (nt + 31) / 32; w++) m = fmaxf(m, warp_red[w]);
        warp_red[0] = m;
    }
    __syncthreads();
    float mx = warp_red[0];

    // pass 2: masked exp + sum (written unnormalized to probs)
    float part = 0.0f;
    for (int v = tid; v < V4; v += nt) {
        float4 r = row4[v];
        float4 e;
        e.x = expf(r.x - mx);
        e.y = expf(r.y - mx);
        e.z = expf(r.z - mx);
        e.w = expf(r.w - mx);
        if (e.x < min_p) e.x = 0.0f;
        if (e.y < min_p) e.y = 0.0f;
        if (e.z < min_p) e.z = 0.0f;
        if (e.w < min_p) e.w = 0.0f;
        out4[v] = e;
        part += e.x + e.y + e.z + e.w;
    }
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
    if (lane == 0) warp_red[warp] = part;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < (nt + 31) / 32; w++) s += warp_red[w];
        warp_red[0] = s;
    }
    __syncthreads();
    float inv = 1.0f / warp_red[0];

    // pass 3: normalize
    for (int v = tid; v < V4; v += nt) {
        float4 e = out4[v];
        out4[v] = make_float4(e.x * inv, e.y * inv, e.z * inv, e.w * inv);
    }
}

__global__ void minp_scalar_kernel(const float* __restrict__ logits, float* __restrict__ probs,
                                   float min_p, int V) {
    int b = blockIdx.x;
    const float* row = logits + (size_t)b * V;
    float* out = probs + (size_t)b * V;
    int tid = threadIdx.x;
    float lmax = -INFINITY;
    for (int v = tid; v < V; v += BLOCK) lmax = fmaxf(lmax, row[v]);
    for (int off = 16; off > 0; off >>= 1)
        lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, off));
    __shared__ float warp_red[32];
    int warp = tid / 32, lane = tid & 31;
    if (lane == 0) warp_red[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        for (int w = 0; w < (BLOCK + 31) / 32; w++) m = fmaxf(m, warp_red[w]);
        warp_red[0] = m;
    }
    __syncthreads();
    float mx = warp_red[0];
    float part = 0.0f;
    for (int v = tid; v < V; v += BLOCK) {
        float e = expf(row[v] - mx);
        if (e < min_p) e = 0.0f;
        out[v] = e;
        part += e;
    }
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
    if (lane == 0) warp_red[warp] = part;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < (BLOCK + 31) / 32; w++) s += warp_red[w];
        warp_red[0] = s;
    }
    __syncthreads();
    float inv = 1.0f / warp_red[0];
    for (int v = tid; v < V; v += BLOCK) out[v] *= inv;
}

// logits, probs are device pointers
extern "C" void solve(const float* logits, float* probs, float min_p, int B, int V) {
    if (V % 4 == 0) {
        minp_f4_kernel<<<B, BLOCK>>>(logits, probs, min_p, V);
    } else {
        minp_scalar_kernel<<<B, BLOCK>>>(logits, probs, min_p, V);
    }
    cudaDeviceSynchronize();
}
