// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Beam Search Step (LeetGPU #98): per batch b, candidates
// cand[b, k, v] = beam_scores[b, k] + token_logprobs[b, k, v]; keep the top
// K over all K·V candidates (sorted descending); write scores, parent beam
// (idx / V), token (idx % V). All candidate scores distinct per batch
// (upstream guarantee) — selection unambiguous. tol 1e-5 on scores.
// Perf: B=16, K=8, V=50000 → 6.4M candidates per batch.
//
// Design: per batch, a two-pass selection.
//   Pass 1 (block per batch): threads compute all candidates and keep a
//     per-thread top-K in registers (insertion, K<=8), then merge into
//     shared memory (thread candidates pooled) and thread 0 selects the
//     global top-K by repeated max (ties impossible per upstream, but use
//     > strict so first-found wins deterministically).
// With B=16 blocks of 256 threads: each thread scans V·K/256 ≈ 1562
// candidates, register top-8, then thread-0 merge over 256·8=2048 candi-
// dates × 8 rounds = 16k compares. Cheap.
#define MAX_K 8
#define MAX_THREADS 256

struct Cand {
    float v;
    int idx;  // flat k*V + v
};

__global__ void beam_step_kernel(const float* beam_scores, const float* token_logprobs,
                                 float* new_beam_scores, int* parent_beam_indices,
                                 int* next_tokens, int B, int K, int V) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    const float* scores_b = beam_scores + (size_t)b * K;
    const float* lp_b = token_logprobs + (size_t)b * K * V;

    // per-thread top-K over strided candidates
    float my_v[MAX_K];
    int my_i[MAX_K];
    int n = 0;
    long long total = (long long)K * V;
    for (long long c = tid; c < total; c += nt) {
        int k = c / V;
        int v = c % V;
        float val = scores_b[k] + lp_b[c];
        if (n < K) {
            int pos = n;
            while (pos > 0 && my_v[pos - 1] < val) {
                my_v[pos] = my_v[pos - 1];
                my_i[pos] = my_i[pos - 1];
                pos--;
            }
            my_v[pos] = val;
            my_i[pos] = (int)c;
            n++;
        } else if (val > my_v[K - 1]) {
            int pos = K - 1;
            while (pos > 0 && my_v[pos - 1] < val) {
                my_v[pos] = my_v[pos - 1];
                my_i[pos] = my_i[pos - 1];
                pos--;
            }
            my_v[pos] = val;
            my_i[pos] = (int)c;
        }
    }

    __shared__ float s_v[MAX_THREADS * MAX_K];
    __shared__ int s_i[MAX_THREADS * MAX_K];
    __shared__ int s_count[MAX_THREADS];
    s_count[tid] = n;
    for (int i = 0; i < n; i++) {
        s_v[tid * MAX_K + i] = my_v[i];
        s_i[tid * MAX_K + i] = my_i[i];
    }
    __syncthreads();

    if (tid == 0) {
        for (int out_i = 0; out_i < K; out_i++) {
            float bv = -INFINITY;
            int bi = -1;
            for (int t = 0; t < nt; t++) {
                for (int i = 0; i < s_count[t]; i++) {
                    float v = s_v[t * MAX_K + i];
                    if (v > bv) {
                        bv = v;
                        bi = s_i[t * MAX_K + i];
                    }
                }
            }
            // remove winner
            for (int t = 0; t < nt && bi >= 0; t++) {
                for (int i = 0; i < s_count[t]; i++) {
                    if (s_i[t * MAX_K + i] == bi) {
                        for (int j = i; j < s_count[t] - 1; j++) {
                            s_v[t * MAX_K + j] = s_v[t * MAX_K + j + 1];
                            s_i[t * MAX_K + j] = s_i[t * MAX_K + j + 1];
                        }
                        s_count[t]--;
                        goto removed;
                    }
                }
            }
        removed:
            new_beam_scores[(size_t)b * K + out_i] = bv;
            parent_beam_indices[(size_t)b * K + out_i] = bi / V;
            next_tokens[(size_t)b * K + out_i] = bi % V;
        }
    }
}

// beam_scores, token_logprobs, new_beam_scores, parent_beam_indices,
// next_tokens are device pointers
extern "C" void solve(const float* beam_scores, const float* token_logprobs,
                      float* new_beam_scores, int* parent_beam_indices, int* next_tokens, int B,
                      int K, int V) {
    beam_step_kernel<<<B, 256>>>(beam_scores, token_logprobs, new_beam_scores,
                                 parent_beam_indices, next_tokens, B, K, V);
    cudaDeviceSynchronize();
}
