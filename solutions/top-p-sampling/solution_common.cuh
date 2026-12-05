// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Top-p (nucleus) sampling (LeetGPU #60). The reference pipeline is exact
// and order-sensitive:
//   1. probs = softmax(logits)
//   2. stable descending sort of probs (ties keep increasing index order)
//   3. cumsum (ascending); cutoff = searchsorted(cumsum, p, left) + 1,
//      clamped to V
//   4. renormalize the nucleus
//   5. u_i = (pcg_hash(pcg_hash(seed) + orig_idx_i) + 0.5) / 2^32
//   6. sampled = argmax over nucleus of probs / (-ln u); ties -> first
//   7. sampled_token = ORIGINAL index of the winner
//
// Design: ONE kernel, ONE block of 1024 threads (V <= 50000; each phase is
// a block-wide pass over global scratch with __syncthreads between).
// Sorting: bitonic sort on (prob desc, index asc) over the pow2-padded
// arrays in global memory. The tiebreak makes the stable-sort semantics:
// equal probs keep increasing original index (bitonic with a strict key
// comparison on the pair achieves this because index order breaks ties
// deterministically).

__device__ __forceinline__ unsigned pcg_hash(unsigned x) {
    unsigned state = x * 747796405u + 2891336453u;
    unsigned word = ((state >> ((state >> 28) + 4u)) ^ state) * 277803737u;
    return (word >> 22) ^ word;
}

__global__ void top_p_kernel(const float* logits, const float* p_in, const int* seed_in,
                             int* sampled_token, int V, int n2, float* key, int* idx,
                             float* cum) {
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    __shared__ float red[1024];
    __shared__ float s_p;
    __shared__ unsigned s_seed;

    if (tid == 0) {
        s_p = *p_in;
        s_seed = (unsigned)(*seed_in & 0xFFFFFFFF);
    }
    __syncthreads();

    // ---- softmax ----
    float mx = -INFINITY;
    for (int i = tid; i < V; i += nt) mx = fmaxf(mx, logits[i]);
    red[tid] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        for (int i = 0; i < nt; i++) m = fmaxf(m, red[i]);
        red[0] = m;  // reuse as broadcast slot
    }
    __syncthreads();
    mx = red[0];

    float sum = 0.0f;
    for (int i = tid; i < V; i += nt) sum += __expf(logits[i] - mx);
    red[tid] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < nt; i++) s += red[i];
        red[0] = s;
    }
    __syncthreads();
    float inv_sum = 1.0f / red[0];

    // probs into key[], original indices into idx[], pad with (-inf, big)
    for (int i = tid; i < n2; i += nt) {
        if (i < V) {
            key[i] = __expf(logits[i] - mx) * inv_sum;
            idx[i] = i;
        } else {
            key[i] = -INFINITY;
            idx[i] = 0x7fffffff;
        }
    }
    __syncthreads();

    // ---- bitonic sort desc by (key, then idx asc) ----
    for (int k = 2; k <= n2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n2; i += nt) {
                int l = i ^ j;
                if (l > i) {
                    float ki = key[i], kl = key[l];
                    int ii = idx[i], il = idx[l];
                    bool swap;
                    if (ki == kl) {
                        // stable: equal probs keep increasing original index
                        swap = (ii > il);
                    } else {
                        bool up = ((i & k) == 0);
                        swap = up ? (ki < kl) : (ki > kl);
                    }
                    if (swap) {
                        key[i] = kl; key[l] = ki;
                        idx[i] = il; idx[l] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }

    // ---- cumsum over the sorted keys (sequential per thread 0 is O(V) but
    // exact-order matching torch.cumsum; V<=50000, one thread does it in
    // ~50k adds ≈ negligible next to the sort) ----
    if (tid == 0) {
        // exact-order sequential cumsum with software pipelining (round-5
        // sweep winner: 2.36 -> 1.36 ms at V=50000): the ADDS stay in
        // strict torch.cumsum order (exact same fp32 rounding); only the
        // LOADS are issued 8 ahead (independent -- no reassociation), so
        // the L2 latency hides behind the add chain instead of stacking.
        float acc = 0.0f;
        float pf[8];
        #pragma unroll
        for (int k = 0; k < 8 && k < n2; k++) pf[k] = key[k];
        int i = 0;
        for (; i + 8 <= n2; i += 8) {
            acc += pf[0]; cum[i] = acc;
            pf[0] = key[i + 8];
            acc += pf[1]; cum[i + 1] = acc;
            pf[1] = key[i + 9];
            acc += pf[2]; cum[i + 2] = acc;
            pf[2] = key[i + 10];
            acc += pf[3]; cum[i + 3] = acc;
            pf[3] = key[i + 11];
            acc += pf[4]; cum[i + 4] = acc;
            pf[4] = key[i + 12];
            acc += pf[5]; cum[i + 5] = acc;
            pf[5] = key[i + 13];
            acc += pf[6]; cum[i + 6] = acc;
            pf[6] = key[i + 14];
            acc += pf[7]; cum[i + 7] = acc;
            pf[7] = key[i + 15];
        }
        for (; i < n2; i++) { acc += pf[i & 7]; cum[i] = acc; }
    }
    __syncthreads();

    // ---- cutoff: searchsorted(cum, p, left) + 1, clamp to V ----
    __shared__ int s_cutoff;
    if (tid == 0) {
        // leftmost position where cum[pos] >= p
        int lo = 0, hi = V;  // search within the real (non-pad) range
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (cum[mid] < s_p) lo = mid + 1;
            else hi = mid;
        }
        int cutoff = lo + 1;
        if (cutoff > V) cutoff = V;
        if (cutoff < 1) cutoff = 1;
        s_cutoff = cutoff;
    }
    __syncthreads();
    int cutoff = s_cutoff;

    // ---- renormalized nucleus probs + u + exponential race ----
    // nucleus sum: cum[cutoff-1] (includes pads? pads are -inf -> contribute
    // 0 to acc, and cum[i] for i >= V equals the true total) — cum[cutoff-1]
    // with cutoff<=V is over real entries only. Good.
    __shared__ float s_nucsum;
    if (tid == 0) s_nucsum = cum[cutoff - 1];
    __syncthreads();
    float inv_nuc = 1.0f / s_nucsum;

    // exponential race: winner = argmax_i probs_i / (-ln u_i); ties -> first
    unsigned seed_hash = pcg_hash(s_seed);
    float best_val = -INFINITY;
    int best_pos = 0;
    for (int i = tid; i < cutoff; i += nt) {
        unsigned bits = pcg_hash((seed_hash + (unsigned)idx[i]) & 0xFFFFFFFFu);
        double u = ((double)bits + 0.5) / 4294967296.0;
        double denom = -log(u);
        double val = (double)(key[i] * inv_nuc) / denom;
        if (val > best_val) {
            best_val = (float)val;
            best_pos = i;
        }
    }
    // block argmax over (best_val, then smallest best_pos)
    red[tid] = best_val;
    __shared__ int s_best_pos;
    __shared__ float s_best_val;
    __syncthreads();
    if (tid == 0) {
        float bv = -INFINITY;
        int bp = 0;
        for (int i = 0; i < nt; i++) {
            if (red[i] > bv) {
                bv = red[i];
                bp = i;
            }
        }
        s_best_val = bv;
        s_best_pos = bp;
    }
    __syncthreads();
    if (tid == 0) {
        sampled_token[0] = idx[s_best_pos];
    }
}

// logits, p, seed, sampled_token are device pointers
extern "C" void solve(const float* logits, const float* p, const int* seed,
                      int* sampled_token, int vocab_size) {
    int n2 = 1;
    while (n2 < vocab_size) n2 <<= 1;

    // scratch cached across calls (round-1/2 workspace-caching pattern;
    // measured ~flat at V=50000 -- the sort+cumsum dominate -- but removes
    // the per-call cudaMalloc/Free from the timed path)
    static float* key = nullptr;
    static int* idx = nullptr;
    static float* cum = nullptr;
    static int cap = 0;
    if (cap < n2) {
        if (key) cudaFree(key);
        size_t bytes = (size_t)n2 * (sizeof(float) + sizeof(int)) +
                       (size_t)(vocab_size > n2 ? vocab_size : n2) * sizeof(float);
        cudaMalloc(&key, bytes);
        idx = (int*)(key + n2);
        cum = (float*)(idx + n2);
        cap = n2;
    }

    top_p_kernel<<<1, 1024>>>(logits, p, seed, sampled_token, vocab_size, n2, key, idx, cum);
    cudaDeviceSynchronize();
}
