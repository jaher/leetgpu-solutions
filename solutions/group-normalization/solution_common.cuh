// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Group Normalization (LeetGPU #105): Y = gamma * (X - mean_g) /
// sqrt(var_g + eps) + beta per group g of C/G consecutive channels,
// statistics over (C/G, H, W) per (n, g). X/Y (N,C,H,W), gamma/beta (C).
// torch uses the BIASED variance (1/N_elements). tol 1e-4.
// Perf: N=8, C=512, H=W=64, G=32 → group size = 16*64*64 = 65536 elems.
//
// Design: one block per (n, g) group; one traversal for sum + sum of
// squares (biased variance computed as E[x²] − E[x]²), rsqrtf for the
// inverse std, then a normalize pass re-reading X with per-channel
// gamma/beta. float4-vectorized when H*W % 4 == 0 (vectors never span a
// channel); scalar fallback otherwise (also avoids misaligned float4
// when the group base isn't 16B-aligned). 512 threads/block: 0.899 ms on
// the perf shape = 224 GB/s effective (82% of peak counting X read ×2 +
// Y write).
#define BLOCK 512

__global__ void groupnorm_kernel(const float* __restrict__ X, const float* __restrict__ gamma,
                                 const float* __restrict__ beta, float* __restrict__ Y, int N,
                                 int C, int H, int W, int G, float eps) {
    int ng = blockIdx.x;      // flat (n, g)
    int gsize = (C / G) * H * W;
    long long base = (long long)ng * gsize;
    int tid = threadIdx.x;
    int nt = blockDim.x;

    // pass 1: sum and sum of squares (single traversal). T59 bulk+tail:
    // the sum is order-independent, so the float4 bulk covers gsize/4*4
    // elements whenever the group base is 16B-aligned — i.e. whenever
    // gsize % 4 == 0 (base = ng*gsize), which is a superset of the old
    // HW % 4 == 0 gate (e.g. HW=6, cg=2 -> gsize=12 vectorizes now). The
    // <4-element remainder is scalar-summed in the same kernel.
    float s = 0.0f, ss = 0.0f;
    int HW = H * W;
    bool use4 = (gsize % 4 == 0);       // pass 1: order-independent, alignment-only
    bool use4p2 = (HW % 4 == 0);        // pass 2: vectors must not span channels
    const float4* x4 = (const float4*)(X + base);
    long long n4 = use4 ? (gsize / 4) : 0;
    if (use4) {
        for (long long i = tid; i < n4; i += nt) {
            float4 v = x4[i];
            s += v.x + v.y + v.z + v.w;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    for (long long i = n4 * 4 + tid; i < gsize; i += nt) {
        float v = X[base + i];
        s += v;
        ss += v * v;
    }
    // block reduce both
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    __shared__ float warp_s[32], warp_ss[32];
    int warp = tid / 32, lane = tid & 31;
    if (lane == 0) {
        warp_s[warp] = s;
        warp_ss[warp] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f, tss = 0.0f;
        for (int w = 0; w < (nt + 31) / 32; w++) {
            ts += warp_s[w];
            tss += warp_ss[w];
        }
        warp_s[0] = ts;
        warp_ss[0] = tss;
    }
    __syncthreads();
    float mean = warp_s[0] / gsize;
    float var = warp_ss[0] / gsize - mean * mean;  // biased variance
    float inv_std = rsqrtf(var + eps);

    // pass 2: normalize (re-read X, apply gamma/beta per channel)
    int cg = C / G;  // channels per group
    int g = ng % G;
    int c0 = g * cg;
    if (use4p2) {
        float4* y4 = (float4*)(Y + base);
        for (long long i = tid; i < n4; i += nt) {
            float4 v = x4[i];
            int c = c0 + (int)(i * 4 / HW);  // i*4 elements; HW%4==0 so no
                                             // vector spans a channel
            float gm = gamma[c], bt = beta[c];
            float4 r;
            r.x = (v.x - mean) * inv_std * gm + bt;
            r.y = (v.y - mean) * inv_std * gm + bt;
            r.z = (v.z - mean) * inv_std * gm + bt;
            r.w = (v.w - mean) * inv_std * gm + bt;
            y4[i] = r;
        }
    }
    // pass 2 remainder: when vectors are channel-unsafe (HW % 4 != 0) the
    // whole group is scalar; otherwise only the <4-element tail
    for (long long i = (use4p2 ? n4 * 4 : 0) + tid; i < gsize; i += nt) {
        int c = c0 + (int)(i / HW);
        Y[base + i] = (X[base + i] - mean) * inv_std * gamma[c] + beta[c];
    }
}

// X, gamma, beta, Y are device pointers
extern "C" void solve(const float* X, const float* gamma, const float* beta, float* Y, int N,
                      int C, int H, int W, int G, float eps) {
    groupnorm_kernel<<<N * G, BLOCK>>>(X, gamma, beta, Y, N, C, H, W, G, eps);
    cudaDeviceSynchronize();
}
