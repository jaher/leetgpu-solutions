// Perf: Speculative Decoding Verification — upstream perf shape B=64, T=8,
// V=32768 with SPARSE probs (K=64 active tokens/position, like the platform
// generator). The walk itself is serial (T<=8 scalar steps, data-dependent),
// so the lever is the rejection-path CDF crossing search:
//   v1: baseline — parallel adjusted-sum + thread-0 SERIAL CDF walk over V
//   v2: v1 with 128 threads/block (occupancy probe)
//   v3: float4 vectorized adjusted-sum (V%4==0), serial walk
//   v4: block-parallel crossing search — contiguous chunks, per-thread
//       exclusive scan (warp scan + warp prefix), each thread walks its own
//       c-element chunk, atomicMin picks the first crossing
// Variants that were tried and rejected in development are documented in
// transcript.md (strided-chunk crossing search is INCORRECT: strided chunks
// are not nested prefixes of the global CDF).
#include <cuda_runtime.h>
#include <cstdio>
#include <random>
#include <vector>

// v1/v2/v3 share the serial-walk kernel; nt is the launch parameter and the
// float4 path is compiled in for v3.
__global__ void sd_serial_kernel(const int* draft_tokens, const float* draft_probs,
                                 const float* target_probs, const float* uniform_samples,
                                 int* output_tokens, int B, int T, int V, bool use_float4) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    __shared__ float s_total;
    __shared__ float s_r;
    __shared__ float warp_sums[32];
    if (tid == 0) s_r = uniform_samples[(size_t)b * (T + 1) + T];
    __syncthreads();
    for (int i = 0; i < T; i++) {
        int tok = draft_tokens[(size_t)b * T + i];
        float p = draft_probs[((size_t)b * T + i) * V + tok];
        float q = target_probs[((size_t)b * T + i) * V + tok];
        float alpha = fminf(1.0f, q / p);
        float u = uniform_samples[(size_t)b * (T + 1) + i];
        if (u < alpha) {
            if (tid == 0) output_tokens[(size_t)b * (T + 1) + i] = tok;
            continue;
        }
        float part = 0.0f;
        if (use_float4 && (V % 4 == 0)) {
            const float4* t4 = (const float4*)(target_probs + ((size_t)b * T + i) * V);
            const float4* d4 = (const float4*)(draft_probs + ((size_t)b * T + i) * V);
            for (int v4 = tid; v4 < V / 4; v4 += nt) {
                float4 tv = t4[v4];
                float4 dv = d4[v4];
                part += fmaxf(tv.x - dv.x, 0.0f) + fmaxf(tv.y - dv.y, 0.0f) +
                        fmaxf(tv.z - dv.z, 0.0f) + fmaxf(tv.w - dv.w, 0.0f);
            }
        } else {
            for (int v = tid; v < V; v += nt) {
                float d = target_probs[((size_t)b * T + i) * V + v] -
                          draft_probs[((size_t)b * T + i) * V + v];
                part += fmaxf(d, 0.0f);
            }
        }
        for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
        int warp = tid / 32, lane = tid & 31;
        if (lane == 0) warp_sums[warp] = part;
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
            for (int w = 0; w < (nt + 31) / 32; w++) total += warp_sums[w];
            s_total = total;
        }
        __syncthreads();
        if (tid == 0) {
            float acc = 0.0f;
            int tok2 = V - 1;
            if (s_total > 0.0f) {
                bool found = false;
                for (int v = 0; v < V; v++) {
                    float d = target_probs[((size_t)b * T + i) * V + v] -
                              draft_probs[((size_t)b * T + i) * V + v];
                    if (d < 0.0f) d = 0.0f;
                    acc += d / s_total;
                    if (acc >= s_r) { tok2 = v; found = true; break; }
                }
                if (!found) tok2 = V - 1;
            } else {
                float fv = ceilf(s_r * (float)V - 1.0f);
                tok2 = (fv < 0.0f) ? 0 : ((fv > (float)(V - 1)) ? (V - 1) : (int)fv);
            }
            output_tokens[(size_t)b * (T + 1) + i] = tok2;
        }
        break;
    }
}

// v4: block-parallel crossing search (the shipped solution.cu design)
__global__ void sd_parallel_kernel(const int* draft_tokens, const float* draft_probs,
                                   const float* target_probs, const float* uniform_samples,
                                   int* output_tokens, int B, int T, int V) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    __shared__ float s_total;
    __shared__ int s_best;
    __shared__ float warp_sums[32];
    __shared__ float warp_base[32];
    float r = uniform_samples[(size_t)b * (T + 1) + T];
    for (int i = 0; i < T; i++) {
        int tok = draft_tokens[(size_t)b * T + i];
        float p = draft_probs[((size_t)b * T + i) * V + tok];
        float q = target_probs[((size_t)b * T + i) * V + tok];
        float alpha = fminf(1.0f, q / p);
        float u = uniform_samples[(size_t)b * (T + 1) + i];
        if (u < alpha) {
            if (tid == 0) output_tokens[(size_t)b * (T + 1) + i] = tok;
            continue;
        }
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
            float thresh = r * s_total;
            float run = warp_base[warp] + warp_incl - part;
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
                float fv = ceilf(r * (float)V - 1.0f);
                tok2 = (fv < 0.0f) ? 0 : ((fv > (float)(V - 1)) ? (V - 1) : (int)fv);
            }
            output_tokens[(size_t)b * (T + 1) + i] = tok2;
        }
        break;
    }
}

int main() {
    const int B = 64, T = 8, V = 32768, K = 64;
    size_t ndp = (size_t)B * T * V;
    std::vector<float> dp(ndp, 0.0f), tp(ndp, 0.0f), us((size_t)B * (T + 1));
    std::vector<int> dt((size_t)B * T);
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<int> perm(V);
    auto sparse = [&](std::vector<float>& P) {
        for (int b = 0; b < B; b++)
            for (int i = 0; i < T; i++) {
                for (int v = 0; v < V; v++) perm[v] = v;
                float wsum = 0;
                std::vector<float> w(K);
                for (int k = 0; k < K; k++) {
                    int j = k + (int)(rng() % (unsigned)(V - k));
                    std::swap(perm[k], perm[j]);
                    w[k] = u01(rng);
                    wsum += w[k];
                }
                for (int k = 0; k < K; k++) P[((size_t)b * T + i) * V + perm[k]] = w[k] / wsum;
            }
    };
    sparse(dp);
    sparse(tp);
    for (int j = 0; j < B * T; j++) {
        float r = u01(rng), acc = 0;
        int tok = V - 1;
        const float* row = &dp[(size_t)j * V];
        for (int v = 0; v < V; v++) {
            acc += row[v];
            if (acc >= r) { tok = v; break; }
        }
        dt[j] = tok;
    }
    for (auto& v : us) v = u01(rng);

    int* d_dt;
    float *d_dp, *d_tp, *d_us;
    int* d_out;
    cudaMalloc(&d_dt, dt.size() * 4);
    cudaMalloc(&d_dp, ndp * 4);
    cudaMalloc(&d_tp, ndp * 4);
    cudaMalloc(&d_us, us.size() * 4);
    cudaMalloc(&d_out, (size_t)B * (T + 1) * 4);
    cudaMemcpy(d_dt, dt.data(), dt.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dp, dp.data(), ndp * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tp, tp.data(), ndp * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_us, us.data(), us.size() * 4, cudaMemcpyHostToDevice);

    cudaEvent_t a, b2;
    cudaEventCreate(&a);
    cudaEventCreate(&b2);
    const int iters = 50;
    auto time = [&](const char* name, auto&& launch) {
        for (int w = 0; w < 5; w++) launch(w);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) launch(it);
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        float ms;
        cudaEventElapsedTime(&ms, a, b2);
        printf("%-42s %.4f ms/call\n", name, ms / iters);
    };
    time("v1 serial walk (256 thr, scalar sum)", [&](int) {
        sd_serial_kernel<<<B, 256>>>(d_dt, d_dp, d_tp, d_us, d_out, B, T, V, false);
    });
    time("v2 serial walk (128 thr, scalar sum)", [&](int) {
        sd_serial_kernel<<<B, 128>>>(d_dt, d_dp, d_tp, d_us, d_out, B, T, V, false);
    });
    time("v3 serial walk (256 thr, float4 sum)", [&](int) {
        sd_serial_kernel<<<B, 256>>>(d_dt, d_dp, d_tp, d_us, d_out, B, T, V, true);
    });
    time("v4 parallel crossing (256 thr)", [&](int) {
        sd_parallel_kernel<<<B, 256>>>(d_dt, d_dp, d_tp, d_us, d_out, B, T, V);
    });
    time("v5 parallel crossing (512 thr)", [&](int) {
        sd_parallel_kernel<<<B, 512>>>(d_dt, d_dp, d_tp, d_us, d_out, B, T, V);
    });
    return 0;
}
