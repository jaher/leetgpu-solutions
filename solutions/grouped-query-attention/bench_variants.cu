// Round-12 variant for GQA: flash-form kernel (warp per row, lane per
// key, smem K/V tiles — the multi-head-attention pattern, the
// transcript's recorded next step) vs the shipped warp-per-(h,m) form.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>
#define KV_TILE 32
__global__ void __launch_bounds__(128)
gqa_flash_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                 const float* __restrict__ V, float* __restrict__ output,
                 int num_q, int num_kv, int S, int D, float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groups = num_q / num_kv;
    const int m = blockIdx.x * 4 + warp;          // one query row per warp
    const bool row_ok = (m < num_q * S);
    const int d4 = D >> 2;
    extern __shared__ float dyn[];
    float* sK = dyn;
    float* sV = dyn + (size_t)KV_TILE * D;
    // query row: head h = (m / S), pos = m % S; kv head = h / groups
    const int h = m / S;
    const int pos = m % S;
    const int kv = h / groups;
    const float* qrow = Q + (size_t)m * D;
    float m_run = -INFINITY, L_run = 0.0f;
    float acc[32];
    for (int i = 0; i < 32; i++) acc[i] = 0.0f;
    for (int n0 = 0; row_ok && n0 < S; n0 += KV_TILE) {
        const int kn = min(KV_TILE, S - n0);
        for (int idx = threadIdx.x; idx < kn * d4; idx += blockDim.x) {
            int r = idx / d4, c4 = idx % d4;
            ((float4*)sK)[r * d4 + c4] = ((const float4*)(K + (size_t)(kv * S + n0 + r) * D))[c4];
            ((float4*)sV)[r * d4 + c4] = ((const float4*)(V + (size_t)(kv * S + n0 + r) * D))[c4];
        }
        __syncthreads();
        int k_idx = n0 + lane;
        if (k_idx < S) {
            const float4* k4 = (const float4*)(sK + lane * D);
            const float4* v4 = (const float4*)(sV + lane * D);
            float part = 0.0f;
            for (int c = 0; c < d4; c++) {
                float4 qv = ((const float4*)qrow)[c];
                float4 kv = k4[c];
                part += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            }
            float score = part * scale;
            float mn = fmaxf(m_run, score);
            float e = __expf(score - mn);
            float rs = (m_run == -INFINITY) ? 0.0f : __expf(m_run - mn);
            L_run = L_run * rs + e;
            for (int c = 0; c < d4; c++) {
                float4 vv = v4[c];
                acc[4*c+0] = acc[4*c+0] * rs + e * vv.x;
                acc[4*c+1] = acc[4*c+1] * rs + e * vv.y;
                acc[4*c+2] = acc[4*c+2] * rs + e * vv.z;
                acc[4*c+3] = acc[4*c+3] * rs + e * vv.w;
            }
            m_run = mn;
        }
        __syncthreads();
    }
    for (int off = 16; off > 0; off >>= 1) {
        float mo = __shfl_down_sync(0xffffffffu, m_run, off);
        float Lo = __shfl_down_sync(0xffffffffu, L_run, off);
        float mn = fmaxf(m_run, mo);
        float rs = (mn == -INFINITY) ? 0.0f : __expf(m_run - mn);
        float rso = (mn == -INFINITY) ? 0.0f : __expf(mo - mn);
        L_run = L_run * rs + Lo * rso;
        for (int c = 0; c < d4; c++) {
            float a0 = acc[4*c+0], a1 = acc[4*c+1], a2 = acc[4*c+2], a3 = acc[4*c+3];
            float b0 = __shfl_down_sync(0xffffffffu, a0, off);
            float b1 = __shfl_down_sync(0xffffffffu, a1, off);
            float b2 = __shfl_down_sync(0xffffffffu, a2, off);
            float b3 = __shfl_down_sync(0xffffffffu, a3, off);
            acc[4*c+0] = a0 * rs + b0 * rso;
            acc[4*c+1] = a1 * rs + b1 * rso;
            acc[4*c+2] = a2 * rs + b2 * rso;
            acc[4*c+3] = a3 * rs + b3 * rso;
        }
        m_run = mn;
    }
    if (lane == 0 && row_ok) {
        float invL = 1.0f / L_run;
        float* o = output + (size_t)m * D;
        for (int c = 0; c < d4; c++)
            ((float4*)o)[c] = make_float4(acc[4*c+0] * invL, acc[4*c+1] * invL,
                                          acc[4*c+2] * invL, acc[4*c+3] * invL);
    }
}
// shipped form (copied from solution_common.cuh for in-process comparison)
__global__ void gqa_ship_kernel(const float* Q, const float* K, const float* V, float* output,
                                int num_q, int num_kv, int S, int D, float scale) {
    int groups = num_q / num_kv;
    int lane = threadIdx.x & 31;
    int elems_per_lane = (D + 31) / 32;
    if (elems_per_lane > 16) elems_per_lane = 16;
    long long idx = (long long)blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    long long total = (long long)num_q * S;
    long long stride = (long long)gridDim.x * (blockDim.x / 32);
    for (; idx < total; idx += stride) {
        int m = idx % S;
        int h = idx / S;
        int kv = h / groups;
        const float* q = Q + idx * D;
        const float* kbase = K + (size_t)kv * S * D;
        const float* vbase = V + (size_t)kv * S * D;
        float* out = output + idx * D;
        float acc[16];
        float mx = -INFINITY;
        float sum = 0.0f;
        for (int e = 0; e < elems_per_lane; e++) acc[e] = 0.0f;
        for (int n = 0; n < S; n++) {
            const float* k = kbase + (size_t)n * D;
            float part = 0.0f;
            for (int i = lane; i < D; i += 32) part += q[i] * k[i];
            for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
            float score = __shfl_sync(0xffffffffu, part, 0) * scale;
            float new_mx = fmaxf(mx, score);
            float rescale = __expf(mx - new_mx);
            float p = __expf(score - new_mx);
            for (int e = 0; e < elems_per_lane; e++) {
                int i = e * 32 + lane;
                if (i < D) acc[e] = acc[e] * rescale + p * vbase[(size_t)n * D + i];
            }
            sum = sum * rescale + p;
            mx = new_mx;
        }
        for (int e = 0; e < elems_per_lane; e++) {
            int i = e * 32 + lane;
            if (i < D) out[i] = acc[e] / sum;
        }
    }
}
int main() {
    int num_q = 32, num_kv = 8, S = 1024, D = 128;
    std::mt19937 rng(80);
    std::normal_distribution<float> nd(0.f, 1.f);
    size_t nq = (size_t)num_q * S * D, nk = (size_t)num_kv * S * D;
    std::vector<float> Q(nq), K(nk), V(nk), O(nq);
    for (auto& v : Q) v = nd(rng);
    for (auto& v : K) v = nd(rng);
    for (auto& v : V) v = nd(rng);
    float *d_q, *d_k, *d_v, *d_o;
    cudaMalloc(&d_q, nq * 4); cudaMalloc(&d_k, nk * 4);
    cudaMalloc(&d_v, nk * 4); cudaMalloc(&d_o, nq * 4);
    cudaMemcpy(d_q, Q.data(), nq * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, K.data(), nk * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, V.data(), nk * 4, cudaMemcpyHostToDevice);
    float scale = 1.0f / sqrtf((float)D);
    double gf = 4.0 * num_q * S * D / 1e9;
    // gate row 0 for the flash variant
    {
        int smem = 2 * KV_TILE * D * 4;
        gqa_flash_kernel<<<(num_q * S + 3) / 4, 128, smem>>>(d_q, d_k, d_v, d_o, num_q, num_kv, S, D, scale);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("flash FAIL: %s\n", cudaGetErrorString(e)); return 1; }
        std::vector<float> got(D);
        cudaMemcpy(got.data(), d_o, D * 4, cudaMemcpyDeviceToHost);
        // host ref for m=0 (h=0, pos=0, kv=0)
        std::vector<double> w(S);
        double mx = -1e30;
        for (int n = 0; n < S; n++) {
            double acc = 0;
            for (int i = 0; i < D; i++) acc += (double)Q[i] * K[(size_t)n * D + i];
            w[n] = acc * scale;
            if (w[n] > mx) mx = w[n];
        }
        double L = 0;
        for (int n = 0; n < S; n++) { w[n] = exp(w[n] - mx); L += w[n]; }
        double worst = 0;
        for (int j = 0; j < D; j++) {
            double acc = 0;
            for (int n = 0; n < S; n++) acc += w[n] / L * (double)V[(size_t)n * D + j];
            double dd = fabs(got[j] - acc) / (1e-4 + 1e-4 * fabs(acc));
            if (dd > worst) worst = dd;
        }
        printf("flash gate m=0: worst %.4f %s\n", worst, worst <= 1 ? "OK" : "FAIL");
    }
    auto time = [&](const char* name, auto&& fn) {
        fn();
        cudaDeviceSynchronize();
        float best = 1e9f;
        for (int run = 0; run < 3; run++)
            for (int r = 0; r < 5; r++) {
                cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                cudaEventRecord(t0);
                fn();
                cudaEventRecord(t1); cudaEventSynchronize(t1);
                float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
            }
        printf("  %-24s %8.4f ms  (%7.1f GFLOPS)\n", name, best, gf / (best / 1e3));
    };
    time("shipped warp-per-(h,m)", [&] {
        gqa_ship_kernel<<<65535, 128>>>(d_q, d_k, d_v, d_o, num_q, num_kv, S, D, scale);
        cudaDeviceSynchronize();
    });
    time("flash lane-per-key", [&] {
        int smem = 2 * KV_TILE * D * 4;
        gqa_flash_kernel<<<(num_q * S + 3) / 4, 128, smem>>>(d_q, d_k, d_v, d_o, num_q, num_kv, S, D, scale);
        cudaDeviceSynchronize();
    });
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    return 0;
}
