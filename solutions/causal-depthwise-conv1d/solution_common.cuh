// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Causal Depthwise Conv1d (LeetGPU #90): output[b,l,d] = bias[d] +
// sum_k weight[d,k] * x[b, l-(K-1-k), d]  (x zero-padded left by K-1;
// weight flipped so weight[d,K-1] taps the oldest position). x (B,L,D),
// weight (D,K), bias (D). tol 1e-4. Perf: B=8, L=2048, D=4096, K=4.
//
// T59 note (bulk + tail): the natural vectorization unit is the 4-channel
// group INSIDE one (b,l) row. When D % 4 != 0 two things go wrong: (a) row
// bases in the (B,L,D) layout are no longer 16B-aligned, so float4 channel
// groups would FAULT (misaligned address, verified on the GB10); (b) flat
// float4 groups over the array would straddle row boundaries, where the
// 4 elements have different (b,l) and cannot share the tap loop or the
// weight/bias loads. The D % 4 != 0 path is therefore an alignment
// fallback (same class as a misaligned-range subarray sum), not an
// all-or-nothing downgrade of vectorizable work: for every D % 4 == 0
// problem the float4 path ALWAYS runs — there is no N-shaped gate that
// strips vectorization from an otherwise-uniform workload.

// scalar: one thread per (b, l, d) output
__global__ void conv_dw_kernel(const float* x, const float* weight, const float* bias,
                               float* output, int B, int L, int D, int K) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * L * D;
    if (i >= total) return;
    int d = (int)(i % D);
    int bl = (int)(i / D);
    int l = bl % L;
    int b = bl / L;
    float acc = bias[d];
    const float* wrow = weight + (size_t)d * K;
    const float* xbase = x + ((size_t)b * L + l) * (size_t)D + d;
    // weight[d,k] taps x[l-(K-1-k)] = x[l + k - (K-1)]
    for (int k = 0; k < K; k++) {
        int src = l + k - (K - 1);
        if (src >= 0) acc += wrow[k] * xbase[(size_t)(src - l) * D];
    }
    output[i] = acc;
}

// float4: each thread handles 4 channels of one (b,l) position
__global__ void conv_dw_f4_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                  const float* __restrict__ bias, float* __restrict__ output,
                                  int B, int L, int D, int K) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long nbl = (long long)B * L;
    int nd4 = D / 4;
    if (i >= (long long)nbl * nd4) return;
    int d4 = (int)(i % nd4);
    int bl = (int)(i / nd4);
    int l = bl % L;
    int b = bl / L;
    const float4* xbase4 = (const float4*)(x + (size_t)b * L * D);
    float4 acc = *((const float4*)(bias) + d4);
    for (int k = 0; k < K; k++) {
        int src = l + k - (K - 1);
        if (src >= 0) {
            // position (b, src), channels 4*d4..4*d4+3: float4 index
            // ((b*L + src)*D)/4 + d4 = (size_t)src*nd4 + d4 (within batch b)
            float4 xv = xbase4[(size_t)src * nd4 + d4];
            // weight for channel c=4*d4+j at tap k: weight[(4*d4+j)*K + k]
            float4 wv;
            wv.x = weight[(size_t)(4 * d4 + 0) * K + k];
            wv.y = weight[(size_t)(4 * d4 + 1) * K + k];
            wv.z = weight[(size_t)(4 * d4 + 2) * K + k];
            wv.w = weight[(size_t)(4 * d4 + 3) * K + k];
            acc.x += wv.x * xv.x;
            acc.y += wv.y * xv.y;
            acc.z += wv.z * xv.z;
            acc.w += wv.w * xv.w;
        }
    }
    float4* orow = (float4*)(output + (size_t)b * L * D + (size_t)l * D);
    orow[d4] = acc;
}

// x, weight, bias, output are device pointers
extern "C" void solve(const float* x, const float* weight, const float* bias, float* output,
                      int B, int L, int D, int K) {
    long long total = (long long)B * L * D;
    if (D % 4 == 0) {
        long long n = (long long)B * L * (D / 4);
        conv_dw_f4_kernel<<<(int)((n + 255) / 256), 256>>>(x, weight, bias, output, B, L, D, K);
    } else {
        int blocks = (int)((total + 255) / 256);
        conv_dw_kernel<<<blocks, 256>>>(x, weight, bias, output, B, L, D, K);
    }
    cudaDeviceSynchronize();
}
