// Perf: INT8 KV-Cache Attention — upstream perf shape H=32, S=8192,
// D=128. K/V streams dominate: 2 × 32 × 8192 × 128 = 67MB.
// Variants:
//   v1: two kernels — scores+max block-per-head, PV+Z thread-per-d
//   v5: v1 + chunked PV (block per head x s-chunk, partials + finalize)
//       (shipped)
//   v2: v1 + int8 dot via float4-style 4-wide int loads (manual 4x unroll)
//   v3: v1 + PV with __ldg on V/scores
//   v4: fused single kernel: block per head, online softmax over s-chunks
//       in shared memory (no score buffer), PV accumulated per d-slice in
//       registers with cross-thread rescale via smem
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

__global__ void scores_kernel_benchv(const float* __restrict__ Q, const signed char* __restrict__ K8,
                              const float* __restrict__ k_scale, float* __restrict__ scores,
                              float* __restrict__ maxout, int H, int S, int D) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    const float* q = Q + (size_t)h * D;
    const signed char* Kh = K8 + (size_t)h * S * D;
    const float* ks = k_scale + (size_t)h * S;
    float inv = rsqrtf((float)D);
    float local_max = -INFINITY;
    for (int s = tid; s < S; s += nt) {
        const signed char* krow = Kh + (size_t)s * D;
        float kscl = ks[s];
        float acc = 0.0f;
        for (int d = 0; d < D; d++) acc += q[d] * ((float)krow[d] * kscl);
        float sc = acc * inv;
        scores[(size_t)h * S + s] = sc;
        local_max = fmaxf(local_max, sc);
    }
    __shared__ float warp_max[32];
    int warp = tid / 32, lane = tid & 31;
    for (int off = 16; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        int nw = (nt + 31) / 32;
        for (int w = 0; w < nw; w++) m = fmaxf(m, warp_max[w]);
        maxout[h] = m;
    }
}

__global__ void pv_kernel(const float* __restrict__ scores, const float* __restrict__ maxout,
                          const signed char* __restrict__ V8, const float* __restrict__ v_scale,
                          float* __restrict__ output, int H, int S, int D) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (d >= D) return;
    const float* sc = scores + (size_t)h * S;
    const signed char* Vh = V8 + (size_t)h * S * D;
    const float* vs = v_scale + (size_t)h * S;
    float m = maxout[h];
    float acc = 0.0f;
    float z = 0.0f;
    for (int s = 0; s < S; s++) {
        float w = expf(sc[s] - m);
        acc += w * ((float)Vh[(size_t)s * D + d] * vs[s]);
        z += w;
    }
    output[(size_t)h * D + d] = acc / z;
}

// v3: PV with __ldg
__global__ void pv_ldg_kernel(const float* __restrict__ scores, const float* __restrict__ maxout,
                              const signed char* __restrict__ V8,
                              const float* __restrict__ v_scale, float* __restrict__ output, int H,
                              int S, int D) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (d >= D) return;
    const float* sc = scores + (size_t)h * S;
    const signed char* Vh = V8 + (size_t)h * S * D;
    const float* vs = v_scale + (size_t)h * S;
    float m = maxout[h];
    float acc = 0.0f;
    float z = 0.0f;
    for (int s = 0; s < S; s++) {
        float w = __ldg(&sc[s]);
        w = expf(w - m);
        acc += w * ((float)__ldg(&Vh[(size_t)s * D + d]) * __ldg(&vs[s]));
        z += w;
    }
    output[(size_t)h * D + d] = acc / z;
}

// v2: scores with 4-wide manual unroll
__global__ void scores_u4_kernel(const float* __restrict__ Q, const signed char* __restrict__ K8,
                                 const float* __restrict__ k_scale, float* __restrict__ scores,
                                 float* __restrict__ maxout, int H, int S, int D) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    const float* q = Q + (size_t)h * D;
    const signed char* Kh = K8 + (size_t)h * S * D;
    const float* ks = k_scale + (size_t)h * S;
    float inv = rsqrtf((float)D);
    float local_max = -INFINITY;
    for (int s = tid; s < S; s += nt) {
        const signed char* krow = Kh + (size_t)s * D;
        float kscl = ks[s];
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        int d = 0;
        for (; d + 3 < D; d += 4) {
            a0 += q[d] * ((float)krow[d] * kscl);
            a1 += q[d + 1] * ((float)krow[d + 1] * kscl);
            a2 += q[d + 2] * ((float)krow[d + 2] * kscl);
            a3 += q[d + 3] * ((float)krow[d + 3] * kscl);
        }
        for (; d < D; d++) a0 += q[d] * ((float)krow[d] * kscl);
        float sc = ((a0 + a1) + (a2 + a3)) * inv;
        scores[(size_t)h * S + s] = sc;
        local_max = fmaxf(local_max, sc);
    }
    __shared__ float warp_max[32];
    int warp = tid / 32, lane = tid & 31;
    for (int off = 16; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        int nw = (nt + 31) / 32;
        for (int w = 0; w < nw; w++) m = fmaxf(m, warp_max[w]);
        maxout[h] = m;
    }
}


// v5: chunked PV — block per (head, s-chunk of S/CH); partial acc[d] and
// partial Z per chunk into global buffers; small finalize kernel combines.
#define CH 8

__global__ void pv_chunk_kernel_benchv(const float* __restrict__ scores, const float* __restrict__ maxout,
                                const signed char* __restrict__ V8,
                                const float* __restrict__ v_scale, float* __restrict__ part_acc,
                                float* __restrict__ part_z, int H, int S, int D) {
    int h = blockIdx.x;
    int chunk = blockIdx.y;              // S / CH chunks
    int d = threadIdx.x;
    if (d >= D) return;
    int s0 = chunk * CH;
    int s1 = min(s0 + CH, S);
    const float* sc = scores + (size_t)h * S;
    const signed char* Vh = V8 + (size_t)h * S * D;
    const float* vs = v_scale + (size_t)h * S;
    float m = maxout[h];
    float acc = 0.0f;
    float z = 0.0f;
    for (int s = s0; s < s1; s++) {
        float w = expf(sc[s] - m);
        acc += w * ((float)Vh[(size_t)s * D + d] * vs[s]);
        z += w;
    }
    long long idx = ((long long)h * gridDim.y + chunk) * D + d;
    part_acc[idx] = acc;
    if (d == 0) part_z[(long long)h * gridDim.y + chunk] = z;
}

__global__ void pv_finalize_kernel_benchv(const float* __restrict__ part_acc,
                                   const float* __restrict__ part_z, float* __restrict__ output,
                                   int H, int D, int nchunks) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    float z = 0.0f;
    for (int c = 0; c < nchunks; c++) {
        acc += part_acc[((long long)h * nchunks + c) * D + d];
        if (d == 0) z += part_z[(long long)h * nchunks + c];
    }
    output[(size_t)h * D + d] = acc / z;
}


// v6: chunked scores — thread per (h, s), block per (h, s-chunk of 256);
// max reduced per block into global atomics-free two-step: per-block max
// to a buffer, then a tiny second kernel takes the final max per head.
__global__ void scores_chunk_kernel(const float* __restrict__ Q,
                                    const signed char* __restrict__ K8,
                                    const float* __restrict__ k_scale, float* __restrict__ scores,
                                    float* __restrict__ block_max, int H, int S, int D) {
    int h = blockIdx.x;
    int schunk = blockIdx.y;
    int tid = threadIdx.x;
    int s = schunk * blockDim.x + tid;
    const float* q = Q + (size_t)h * D;
    const signed char* Kh = K8 + (size_t)h * S * D;
    const float* ks = k_scale + (size_t)h * S;
    float inv = rsqrtf((float)D);
    float sc = -INFINITY;
    if (s < S) {
        const signed char* krow = Kh + (size_t)s * D;
        float kscl = ks[s];
        float acc = 0.0f;
        for (int d = 0; d < D; d++) acc += q[d] * ((float)krow[d] * kscl);
        sc = acc * inv;
        scores[(size_t)h * S + s] = sc;
    }
    // block max
    __shared__ float warp_max[8];
    for (int off = 16; off > 0; off >>= 1)
        sc = fmaxf(sc, __shfl_down_sync(0xffffffffu, sc, off));
    int warp = tid / 32, lane = tid & 31;
    if (lane == 0 && warp < 8) warp_max[warp] = sc;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        int nw = (blockDim.x + 31) / 32;
        for (int w = 0; w < nw && w < 8; w++) m = fmaxf(m, warp_max[w]);
        block_max[(long long)h * gridDim.y + schunk] = m;
    }
}

__global__ void max_finalize_kernel(const float* __restrict__ block_max, float* __restrict__ maxout,
                                    int H, int nchunks) {
    int h = blockIdx.x;
    float m = -INFINITY;
    for (int c = 0; c < nchunks; c++) m = fmaxf(m, block_max[(long long)h * nchunks + c]);
    maxout[h] = m;
}

int main() {
    const int H = 32, S = 8192, D = 128;
    size_t nq = (size_t)H * D, nkv = (size_t)H * S * D, ns = (size_t)H * S;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> u01(0.f, 1.f);
    std::uniform_int_distribution<int> i8(-128, 127);
    std::vector<float> Q(nq), ks(ns), vs(ns);
    std::vector<signed char> K8(nkv), V8(nkv);
    for (auto& v : Q) v = nd(rng);
    for (auto& v : K8) v = (signed char)i8(rng);
    for (auto& v : V8) v = (signed char)i8(rng);
    for (auto& v : ks) v = u01(rng) * 0.1f + 0.01f;
    for (auto& v : vs) v = u01(rng) * 0.1f + 0.01f;
    float *dQ, *dKS, *dVS, *dO, *dSC, *dMO;
    signed char *dK8, *dV8;
    cudaMalloc(&dQ, nq * 4); cudaMalloc(&dKS, ns * 4); cudaMalloc(&dVS, ns * 4);
    cudaMalloc(&dO, nq * 4); cudaMalloc(&dSC, ns * 4); cudaMalloc(&dMO, H * 4);
    cudaMalloc(&dK8, nkv); cudaMalloc(&dV8, nkv);
    float* dPA; float* dPZ;
    cudaMalloc(&dPA, (size_t)H * ((S + CH - 1) / CH) * D * 4);
    cudaMalloc(&dPZ, (size_t)H * ((S + CH - 1) / CH) * 4);
    float* dBMAX;
    cudaMalloc(&dBMAX, (size_t)H * ((S + 255) / 256) * 4);
    cudaMemcpy(dQ, Q.data(), nq * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dKS, ks.data(), ns * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dVS, vs.data(), ns * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dK8, K8.data(), nkv, cudaMemcpyHostToDevice);
    cudaMemcpy(dV8, V8.data(), nkv, cudaMemcpyHostToDevice);
    cudaEvent_t a, b2;
    cudaEventCreate(&a);
    cudaEventCreate(&b2);
    const int iters = 20;
    auto time = [&](const char* name, auto&& launch) {
        for (int w = 0; w < 3; w++) launch(w);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) launch(it);
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        float ms;
        cudaEventElapsedTime(&ms, a, b2);
        printf("%-40s %.4f ms\n", name, ms / iters);
    };
    time("v1 two-kernel", [&](int) {
        scores_kernel_benchv<<<H, 256>>>(dQ, dK8, dKS, dSC, dMO, H, S, D);
        pv_kernel<<<H, D>>>(dSC, dMO, dV8, dVS, dO, H, S, D);
    });
    time("v2 scores unroll4 + pv", [&](int) {
        scores_u4_kernel<<<H, 256>>>(dQ, dK8, dKS, dSC, dMO, H, S, D);
        pv_kernel<<<H, D>>>(dSC, dMO, dV8, dVS, dO, H, S, D);
    });
    time("v3 pv + __ldg", [&](int) {
        scores_kernel_benchv<<<H, 256>>>(dQ, dK8, dKS, dSC, dMO, H, S, D);
        pv_ldg_kernel<<<H, D>>>(dSC, dMO, dV8, dVS, dO, H, S, D);
    });
    {
        const int ch_pv = 8;
        auto chunked = [&](int ch) {
            int nchunks = (S + ch - 1) / ch;
            dim3 grid(H, nchunks);
            pv_chunk_kernel_benchv<<<grid, D>>>(dSC, dMO, dV8, dVS, dPA, dPZ, H, S, D);
            pv_finalize_kernel_benchv<<<H, D>>>(dPA, dPZ, dO, H, D, nchunks);
        };
        auto chunked_full = [&](int schunk) {
            int nsc = (S + schunk - 1) / schunk;
            dim3 gs(H, nsc);
            scores_chunk_kernel<<<gs, schunk>>>(dQ, dK8, dKS, dSC, dBMAX, H, S, D);
            max_finalize_kernel<<<H, 1>>>(dBMAX, dMO, H, nsc);
            int nchunks = (S + ch_pv - 1) / ch_pv;
            dim3 grid(H, nchunks);
            pv_chunk_kernel_benchv<<<grid, D>>>(dSC, dMO, dV8, dVS, dPA, dPZ, H, S, D);
            pv_finalize_kernel_benchv<<<H, D>>>(dPA, dPZ, dO, H, D, nchunks);
        };
        float ms6;
        for (int w = 0; w < 3; w++) chunked_full(256);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) chunked_full(256);
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        cudaEventElapsedTime(&ms6, a, b2);
        printf("%-40s %.4f ms\n", "v6 chunked scores+PV (256/chunk)", ms6 / iters);
        (void)0;
        for (int w = 0; w < 3; w++) chunked(8);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) chunked(8);
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        float ms;
        cudaEventElapsedTime(&ms, a, b2);
        printf("%-40s %.4f ms\n", "v5 chunked PV CH=8 (shipped)", ms / iters);
        for (int w = 0; w < 3; w++) chunked(2);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) chunked(2);
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        cudaEventElapsedTime(&ms, a, b2);
        printf("%-40s %.4f ms\n", "v5b chunked PV (CH=2)", ms / iters);
        for (int w = 0; w < 3; w++) chunked(32);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) chunked(32);
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        cudaEventElapsedTime(&ms, a, b2);
        printf("%-40s %.4f ms\n", "v5c chunked PV (CH=32)", ms / iters);
    }
    // cross-check
    {
        std::vector<float> o1(nq), o2(nq);
        scores_kernel_benchv<<<H, 256>>>(dQ, dK8, dKS, dSC, dMO, H, S, D);
        pv_kernel<<<H, D>>>(dSC, dMO, dV8, dVS, dO, H, S, D);
        cudaDeviceSynchronize();
        cudaMemcpy(o1.data(), dO, nq * 4, cudaMemcpyDeviceToHost);
        scores_u4_kernel<<<H, 256>>>(dQ, dK8, dKS, dSC, dMO, H, S, D);
        pv_ldg_kernel<<<H, D>>>(dSC, dMO, dV8, dVS, dO, H, S, D);
        cudaDeviceSynchronize();
        cudaMemcpy(o2.data(), dO, nq * 4, cudaMemcpyDeviceToHost);
        float maxd = 0;
        for (size_t j = 0; j < nq; j++) maxd = fmaxf(maxd, fabsf(o1[j] - o2[j]));
        printf("v1 vs v2/v3 max diff: %g\n", maxd);
    }
    return 0;
}
