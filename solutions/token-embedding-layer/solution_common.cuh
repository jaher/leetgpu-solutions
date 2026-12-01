// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Token Embedding Layer (LeetGPU #106): out[b,t,:] = LayerNorm(
//   token_embeddings[token_ids[b,t]] + position_embeddings[position_ids[t]]
// ) * gamma + beta. LayerNorm over D with BIASED variance and eps.
// tol 1e-4. Perf: B=32, T=512, D=768.
//
// Design: one block per (b, t) row; D=768 floats staged in shared memory
// (3KB), single-traversal sum/sumsq, rsqrtf, normalize with gamma/beta.
// Embedding lookups are coalesced across the block.
#define BLOCK 256

__global__ void tokemb_kernel(const int* __restrict__ token_ids, const int* __restrict__ pos_ids,
                              const float* __restrict__ tok_emb,
                              const float* __restrict__ pos_emb, const float* __restrict__ gamma,
                              const float* __restrict__ beta, float* __restrict__ output, int T,
                              int D, float eps) {
    int row = blockIdx.x;  // flat b*T + t
    int b = row / T;
    int t = row % T;
    int tid = threadIdx.x;
    const bool f4_mode = ((D & 3) == 0);
    // T59 note: this per-row check IS the 2-D+ interior/edge test (same
    // launch, no whole-problem branch). For D % 4 != 0 the row bases
    // tok*D / pos*D are misaligned, so the float4 gather would fault and
    // the scalar row loop is the only legal path — an alignment fallback,
    // not an all-or-nothing downgrade (the perf shape D=768 always takes
    // the float4 gather).

    extern __shared__ float sx[];  // D floats
    int tok = token_ids[(size_t)b * T + t];
    int pos = pos_ids[t];
    const float* te = tok_emb + (size_t)tok * D;
    const float* pe = pos_emb + (size_t)pos * D;
    if (f4_mode) {
        // D % 4 == 0: token/position row bases are 16B-aligned — float4 gather
        int d4 = D >> 2;
        const float4* te4 = (const float4*)te;
        const float4* pe4 = (const float4*)pe;
        float4* sx4 = (float4*)sx;
        for (int d = tid; d < d4; d += BLOCK) {
            float4 a = te4[d], bb = pe4[d];
            sx4[d] = make_float4(a.x + bb.x, a.y + bb.y, a.z + bb.z, a.w + bb.w);
        }
    } else {
        for (int d = tid; d < D; d += BLOCK) sx[d] = te[d] + pe[d];
    }
    __syncthreads();

    float s = 0.0f, ss = 0.0f;
    for (int d = tid; d < D; d += BLOCK) {
        float v = sx[d];
        s += v;
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    __shared__ float ws[32], wss[32];
    int warp = tid / 32, lane = tid & 31;
    if (lane == 0) {
        ws[warp] = s;
        wss[warp] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        float ts = 0, tss = 0;
        for (int w = 0; w < (BLOCK + 31) / 32; w++) {
            ts += ws[w];
            tss += wss[w];
        }
        ws[0] = ts;
        wss[0] = tss;
    }
    __syncthreads();
    float mean = ws[0] / D;
    float inv_std = rsqrtf(wss[0] / D - mean * mean + eps);

    float* out = output + (size_t)row * D;
    for (int d = tid; d < D; d += BLOCK)
        out[d] = (sx[d] - mean) * inv_std * gamma[d] + beta[d];
}

// token_ids, position_ids, token_embeddings, position_embeddings, gamma,
// beta, output are device pointers
extern "C" void solve(const int* token_ids, const int* position_ids, const float* token_embeddings,
                      const float* position_embeddings, const float* gamma, const float* beta,
                      float* output, int B, int T, int V, int P, int D, float eps) {
    (void)V;
    (void)P;
    size_t smem = (size_t)D * sizeof(float);
    tokemb_kernel<<<B * T, BLOCK, smem>>>(token_ids, position_ids, token_embeddings,
                                          position_embeddings, gamma, beta, output, T, D, eps);
    cudaDeviceSynchronize();
}
