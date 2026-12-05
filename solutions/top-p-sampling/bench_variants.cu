// Round-5 variants for top-p-sampling (measurement harness).
//   v0: shipped (per-call malloc, 1-block bitonic over n2=65536)
//   v1: cached workspace (no per-call malloc/free)
//   v2: v1 with the bitonic sort REMOVED (wrong result — times the sort's
//       share only)
//   v3: v1 with the cumsum removed (times its share)
//   v4: v1 with 512 threads (sync cost scales with block size)
#include <cuda_runtime.h>
#include <math.h>
#include <cstdio>
#include <vector>
#include <random>

__device__ __forceinline__ unsigned pcg_hash(unsigned x) {
    unsigned state = x * 747796405u + 2891336453u;
    unsigned word = ((state >> ((state >> 28) + 4u)) ^ state) * 277803737u;
    return (word >> 22) ^ word;
}

template <bool DO_SORT, bool DO_CUM, int NT>
__global__ void tp_kernel(const float* logits, const float* p_in, const int* seed_in,
                          int* sampled_token, int V, int n2, float* key, int* idx,
                          float* cum) {
    const int tid = threadIdx.x;
    __shared__ float red[1024];
    __shared__ float s_p;
    __shared__ unsigned s_seed;
    if (tid == 0) { s_p = *p_in; s_seed = (unsigned)(*seed_in); }
    __syncthreads();
    float mx = -INFINITY;
    for (int i = tid; i < V; i += NT) mx = fmaxf(mx, logits[i]);
    red[tid] = mx;
    __syncthreads();
    if (tid == 0) { float m = -INFINITY; for (int i = 0; i < NT; i++) m = fmaxf(m, red[i]); red[0] = m; }
    __syncthreads();
    mx = red[0];
    float sum = 0.0f;
    for (int i = tid; i < V; i += NT) sum += __expf(logits[i] - mx);
    red[tid] = sum;
    __syncthreads();
    if (tid == 0) { float s = 0.0f; for (int i = 0; i < NT; i++) s += red[i]; red[0] = s; }
    __syncthreads();
    float inv_sum = 1.0f / red[0];
    for (int i = tid; i < n2; i += NT) {
        if (i < V) { key[i] = __expf(logits[i] - mx) * inv_sum; idx[i] = i; }
        else { key[i] = -INFINITY; idx[i] = 0x7fffffff; }
    }
    __syncthreads();
    if (DO_SORT) {
        for (int k = 2; k <= n2; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < n2; i += NT) {
                    int l = i ^ j;
                    if (l > i) {
                        float ki = key[i], kl = key[l];
                        int ii = idx[i], il = idx[l];
                        bool swap;
                        if (ki == kl) swap = (ii > il);
                        else { bool up = ((i & k) == 0); swap = up ? (ki < kl) : (ki > kl); }
                        if (swap) { key[i] = kl; key[l] = ki; idx[i] = il; idx[l] = ii; }
                    }
                }
                __syncthreads();
            }
        }
    } else {
        __syncthreads();
    }
    if (DO_CUM) {
        if (tid == 0) {
            // exact-order sequential cumsum with software pipelining: the
            // ADDS stay in strict order (exact torch.cumsum semantics);
            // only the LOADS are issued ahead (independent, no
            // reassociation) — hides the L2 latency behind the adds.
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
    } else {
        if (tid == 0) { float acc = 0; for (int i = 0; i < n2; i++) { acc += key[i]; cum[i] = 1.0f; } }
        __syncthreads();
    }
    __shared__ int s_cutoff;
    if (tid == 0) {
        int lo = 0, hi = V;
        while (lo < hi) { int mid = (lo + hi) / 2; if (cum[mid] < s_p) lo = mid + 1; else hi = mid; }
        int cutoff = lo + 1; if (cutoff > V) cutoff = V; if (cutoff < 1) cutoff = 1;
        s_cutoff = cutoff;
    }
    __syncthreads();
    int cutoff = s_cutoff;
    __shared__ float s_nucsum;
    if (tid == 0) s_nucsum = DO_CUM ? cum[cutoff - 1] : 1.0f;
    __syncthreads();
    float inv_nuc = 1.0f / s_nucsum;
    unsigned seed_hash = pcg_hash(s_seed);
    float best_val = -INFINITY;
    int best_pos = 0;
    for (int i = tid; i < cutoff; i += NT) {
        unsigned bits = pcg_hash((seed_hash + (unsigned)idx[i]) & 0xFFFFFFFFu);
        double u = ((double)bits + 0.5) / 4294967296.0;
        double denom = -log(u);
        double val = (double)(key[i] * inv_nuc) / denom;
        if (val > best_val) { best_val = (float)val; best_pos = i; }
    }
    red[tid] = best_val;
    __shared__ int s_best_pos;
    __syncthreads();
    if (tid == 0) {
        float bv = -INFINITY; int bp = 0;
        for (int i = 0; i < NT; i++) if (red[i] > bv) { bv = red[i]; bp = i; }
        s_best_pos = bp;
    }
    __syncthreads();
    if (tid == 0) sampled_token[0] = idx[s_best_pos];
}
int main() {
    int V = 50000, n2 = 65536;
    std::mt19937 rng(60);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> L(V);
    for (auto& v : L) v = nd(rng);
    float p = 0.9f; int seed = 42;
    float *d_l, *d_p, *d_key, *d_cum; int *d_s, *d_seed, *d_idx;
    cudaMalloc(&d_l, V * 4); cudaMalloc(&d_p, 4); cudaMalloc(&d_s, 4); cudaMalloc(&d_seed, 4);
    cudaMalloc(&d_key, n2 * 4); cudaMalloc(&d_idx, n2 * 4); cudaMalloc(&d_cum, V * 4);
    cudaMemcpy(d_l, L.data(), V * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p, &p, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_seed, &seed, 4, cudaMemcpyHostToDevice);
    auto run = [&](const char* name, auto&& fn) {
        fn();
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  %-34s FAIL: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); return; }
        float best = 1e9f;
        for (int run2 = 0; run2 < 3; run2++)
            for (int r = 0; r < 5; r++) {
                cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                cudaEventRecord(t0);
                fn();
                cudaEventRecord(t1); cudaEventSynchronize(t1);
                float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
            }
        printf("  %-34s %8.4f ms\n", name, best);
    };
    run("v0 shipped (malloc + 1024thr)", [&] {
        float* key; size_t bytes = (size_t)n2 * 8 + (size_t)V * 4;
        cudaMalloc(&key, bytes);
        int* idx = (int*)(key + n2);
        float* cum = (float*)(idx + n2);
        tp_kernel<true, true, 1024><<<1, 1024>>>(d_l, d_p, d_seed, d_s, V, n2, key, idx, cum);
        cudaDeviceSynchronize();
        cudaFree(key);
    });
    run("v1 cached workspace", [&] {
        tp_kernel<true, true, 1024><<<1, 1024>>>(d_l, d_p, d_seed, d_s, V, n2, d_key, d_idx, d_cum);
        cudaDeviceSynchronize();
    });
    run("v2 sort-removed (times sort share)", [&] {
        tp_kernel<false, true, 1024><<<1, 1024>>>(d_l, d_p, d_seed, d_s, V, n2, d_key, d_idx, d_cum);
        cudaDeviceSynchronize();
    });
    run("v3 cum-removed (times cum share)", [&] {
        tp_kernel<true, false, 1024><<<1, 1024>>>(d_l, d_p, d_seed, d_s, V, n2, d_key, d_idx, d_cum);
        cudaDeviceSynchronize();
    });
    run("v4 512 threads", [&] {
        tp_kernel<true, true, 512><<<1, 512>>>(d_l, d_p, d_seed, d_s, V, n2, d_key, d_idx, d_cum);
        cudaDeviceSynchronize();
    });
    cudaFree(d_l); cudaFree(d_p); cudaFree(d_s); cudaFree(d_seed);
    cudaFree(d_key); cudaFree(d_idx); cudaFree(d_cum);
    return 0;
}
