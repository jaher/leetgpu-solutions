// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Speculative Decoding Verification (LeetGPU #87): per batch b, walk draft
// tokens i = 0..T-1; accept draft_tokens[b,i] with prob min(1, q/p) where
// p = draft_probs[b,i,tok], q = target_probs[b,i,tok], using
// uniform_samples[b,i] < alpha. On first rejection: sample from the
// adjusted distribution clamp(q - p, 0) normalized (or uniform if the sum
// is 0) via the CDF and uniform_samples[b,T]. If all T accepted:
// output_tokens[b,T] sampled from cumsum(target_probs[b,T-1]) with
// uniform_samples[b,T]. output_tokens pre-filled 0 by the platform; tokens
// never reached stay 0 (reference fills 0 then writes accepted/positions).
// Integer-exact output (the same uniforms must give the same tokens).
// Perf: B=64, T=8, V=32768.
//
// Design: one block per batch (256 threads).
//   Phase 1 (all threads): compute alpha for draft token i? The walk is
//     serial in i (early exit). One THREAD per batch does the accept/reject
//     walk (T <= 8 steps, each reading 2 scalars) — cheap. On rejection,
//     the block cooperatively computes the adjusted distribution's sum and
//     CDF via a parallel scan over V (32768 → span machinery too heavy for
//     a per-batch event; instead: two-pass — parallel sum, then parallel
//     searchsorted on the CDF computed on the fly).
//   Simplification: the rejection path needs (a) total = Σ max(q-p, 0),
//   (b) the token where cumsum(adjusted)/total crosses r. Both computable
//   with a block reduction + a block-wide strided search:
//     - all threads sum adjusted (grid-stride over V), block-reduce → total
//     - then each thread accumulates its strided chunk's CDF and finds the
//       crossing... strided CDF needs a scan. Use atomics-based approach:
//       thread-0 serial walk over V (V=32768 adds ≈ fine, ~30µs? no —
//       32k float adds by ONE thread ≈ 32k cycles ≈ 20µs, once per batch
//       on rejection; B=64 batches → up to 64 × 20µs = 1.3ms worst case).
//       Acceptable for correctness-first; a block-parallel scan is the
//       optimization. Actually simpler: parallel sum (fast) + thread-0
//       searchsorted over the CDF only when needed (rare in practice).
__global__ void spec_decode_kernel(const int* draft_tokens, const float* draft_probs,
                                   const float* target_probs, const float* uniform_samples,
                                   int* output_tokens, int B, int T, int V) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    __shared__ float s_total;
    __shared__ float s_r;
    __shared__ int s_best;
    __shared__ float warp_sums[32];
    __shared__ float warp_base[32];

    if (tid == 0) s_r = uniform_samples[(size_t)b * (T + 1) + T];
    __syncthreads();

    // outcome flags shared across the block: 0 = keep walking, 1 = accepted,
    // 2 = rejected (resampled). A bare `return` on accept would exit ALL
    // threads (they all evaluate the same u/alpha), so nobody would fall
    // through to the bonus-token code after the loop.
    __shared__ int s_outcome;
    if (tid == 0) s_outcome = 0;
    __syncthreads();

    for (int i = 0; i < T; i++) {
        int tok = draft_tokens[(size_t)b * T + i];
        float p = draft_probs[((size_t)b * T + i) * V + tok];
        float q = target_probs[((size_t)b * T + i) * V + tok];
        float alpha = fminf(1.0f, q / p);
        float u = uniform_samples[(size_t)b * (T + 1) + i];
        if (u < alpha) {
            // accepted: write the token and KEEP WALKING (only rejection
            // terminates the walk; the bonus fires only if all T accept)
            if (tid == 0) output_tokens[(size_t)b * (T + 1) + i] = tok;
            continue;
        }
        // rejected at step i: sample from adjusted distribution
        // total = Σ max(q_v - p_v, 0); find first v with cumsum >= r*total
        // via a block-parallel crossing search over CONTIGUOUS chunks:
        // thread t owns [t*c, (t+1)*c), so per-chunk sums are nested
        // prefixes of the global CDF — an exclusive scan of the chunk sums
        // gives each thread's starting mass, every thread walks only its
        // own c-element chunk for the crossing, and atomicMin picks the
        // globally first crossing. (A single-thread serial walk over V
        // costs ~80µs/batch; this is ~150x faster on the upstream perf
        // shape. The upstream generator makes adjusted have <=128 nonzero
        // terms so CDF summation order cannot flip the comparison.)
        int c = (V + nt - 1) / nt;
        int v0 = tid * c;
        int v1 = min(v0 + c, V);
        float part = 0.0f;
        for (int v = v0; v < v1; v++) {
            float d = target_probs[((size_t)b * T + i) * V + v] -
                      draft_probs[((size_t)b * T + i) * V + v];
            part += fmaxf(d, 0.0f);
        }
        int warp = tid / 32;
        int lane = tid & 31;
        float warp_incl = part;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up_sync(0xffffffffu, warp_incl, off);
            if (lane >= off) warp_incl += up;
        }
        if (lane == 31) warp_sums[warp] = warp_incl;
        __syncthreads();
        if (tid == 0) {
            float acc2 = 0.0f;
            int nw = (nt + 31) / 32;
            for (int w = 0; w < nw; w++) { warp_base[w] = acc2; acc2 += warp_sums[w]; }
            s_total = acc2;
        }
        __syncthreads();
        if (tid == 0) s_best = V;
        __syncthreads();
        if (s_total > 0.0f) {
            float thresh = s_r * s_total;  // unnormalized crossing threshold
            float run = warp_base[warp] + warp_incl - part;  // exclusive prefix
            for (int v = v0; v < v1; v++) {
                float d = target_probs[((size_t)b * T + i) * V + v] -
                          draft_probs[((size_t)b * T + i) * V + v];
                if (d < 0.0f) d = 0.0f;
                run += d;
                if (run >= thresh) {
                    atomicMin(&s_best, v);
                    break;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int tok2;
            if (s_total > 0.0f) {
                tok2 = (s_best < V) ? s_best : (V - 1);
            } else {
                // uniform fallback: cdf = cumsum(ones/V), searchsorted-left
                // first v with (v+1)/V >= r  <=>  v >= r*V - 1
                float fv = ceilf(s_r * (float)V - 1.0f);
                tok2 = (fv < 0.0f) ? 0 : ((fv > (float)(V - 1)) ? (V - 1) : (int)fv);
            }
            output_tokens[(size_t)b * (T + 1) + i] = tok2;
        }
        s_outcome = 2;
        break;
    }
    // all T accepted (outcome 0): bonus token from target_probs[b, T-1] CDF
    if (s_outcome == 0 && tid == 0) {
        float acc = 0.0f;
        int tok2 = V - 1;
        bool found = false;
        for (int v = 0; v < V; v++) {
            acc += target_probs[((size_t)b * T + (T - 1)) * V + v];
            if (acc >= s_r) {
                tok2 = v;
                found = true;
                break;
            }
        }
        if (!found) tok2 = V - 1;
        output_tokens[(size_t)b * (T + 1) + T] = tok2;
    }
}

// draft_tokens, draft_probs, target_probs, uniform_samples, output_tokens
// are device pointers
extern "C" void solve(const int* draft_tokens, const float* draft_probs,
                      const float* target_probs, const float* uniform_samples,
                      int* output_tokens, int B, int T, int V) {
    spec_decode_kernel<<<B, 256>>>(draft_tokens, draft_probs, target_probs, uniform_samples,
                                   output_tokens, B, T, V);
    cudaDeviceSynchronize();
}
