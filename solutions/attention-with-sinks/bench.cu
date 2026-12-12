// Perf: Attention With Sinks — upstream perf shape M=5000, d=128,
// ns=4, ws=1024. Variants:
//   v0: warp-per-row online softmax, __ldg form (the round-18 shipped kernel;
//       kept as the CUDA-core fallback for d != 128)
//   vT: round-21 6-call 3xTF32 mma tensor flash (64-row blocks, 64-key
//       tiles, exact sink/window mask in the QK epilogue) — shipped for
//       d == 128 on sm_121
// Cross-check: vT vs v0 with the harness bar (1e-5 + 1e-5|ref|).
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// ---------------- baseline (shipped v3 form) ----------------
__device__ __forceinline__ void fold_key(const float* __restrict__ krow,
                                         const float* __restrict__ vrow, const float* qv,
                                         float* acc, float* m, float* sum, int d, int lane,
                                         int dl, float inv_scale) {
    float part = 0.0f;
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        if (idx < d) part += qv[t] * __ldg(&krow[idx]);
    }
    for (int off = 16; off > 0; off >>= 1)
        part += __shfl_down_sync(0xffffffffu, part, off);
    float score = __shfl_sync(0xffffffffu, part, 0) * inv_scale;
    float m2 = fmaxf(*m, score);
    float w_new = expf(score - m2);
    float scale_old = (*m == -INFINITY) ? 0.0f : expf(*m - m2);
    *sum = *sum * scale_old + w_new;
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        if (idx < d) acc[t] = acc[t] * scale_old + w_new * __ldg(&vrow[idx]);
    }
    *m = m2;
}

__global__ void sa_ldg_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                              const float* __restrict__ V, float* __restrict__ output, int M,
                              int d, int ns, int ws) {
    int block_rows = blockDim.x / 32;
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int i = blockIdx.x * block_rows + warp;
    if (i >= M) return;
    const float* qrow = Q + (size_t)i * d;
    int dl = (d + 31) / 32;
    if (dl > 16) dl = 16;
    float qv[16];
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        qv[t] = (idx < d) ? qrow[idx] : 0.0f;
    }
    float m = -INFINITY, sum = 0.0f;
    float acc[16];
    for (int t = 0; t < dl; t++) acc[t] = 0.0f;
    float inv_scale = rsqrtf((float)d);
    int s1end = ns < i + 1 ? ns : i + 1;
    for (int j = 0; j < s1end; j++)
        fold_key(K + (size_t)j * d, V + (size_t)j * d, qv, acc, &m, &sum, d, lane, dl,
                 inv_scale);
    int wstart = i - ws + 1;
    if (wstart < s1end) wstart = s1end;
    for (int j = wstart; j <= i; j++)
        fold_key(K + (size_t)j * d, V + (size_t)j * d, qv, acc, &m, &sum, d, lane, dl,
                 inv_scale);
    float inv = 1.0f / sum;
    float* orow = output + (size_t)i * d;
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        if (idx < d) orow[idx] = acc[t] * inv;
    }
}

// ---------------- tensor flash (6-call 3xTF32) ----------------
#define AWS_QROWS 64
#define AWS_KTILE 64
#define AWS_D 128

__device__ __forceinline__ float aws_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void aws_mma_tf32(float* d, const float* a, const float* b,
                                            const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// grid (ceil(M/64),), 512 threads.
__global__ void __launch_bounds__(512)
aws_tensor_kernel_benchv(const float* __restrict__ Q, const float* __restrict__ K,
                  const float* __restrict__ V, float* __restrict__ out, int M,
                  int ns, int ws, float scale) {
    extern __shared__ float smem[];
    float* sQ  = smem;
    float* sKV = sQ + AWS_QROWS * AWS_D;
    float* sSc = sKV + AWS_KTILE * AWS_D;
    float* sM  = sSc + AWS_QROWS * AWS_KTILE;
    float* sL  = sM + AWS_QROWS;
    float* sRs = sL + AWS_QROWS;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * AWS_QROWS;
    const int wt = warp >> 2;
    const int kr = warp & 3;

    for (int idx = tid; idx < AWS_QROWS * AWS_D; idx += 512) {
        int r = idx / AWS_D, c = idx % AWS_D;
        int gi = row0 + r;
        float v = 0.f;
        if (gi < M) v = Q[(size_t)gi * AWS_D + c];
        sQ[r * AWS_D + c] = v;
    }
    for (int idx = tid; idx < AWS_QROWS; idx += 512) {
        sM[idx] = -INFINITY;
        sL[idx] = 0.f;
    }
    __syncthreads();

    float pvm[4][4], pv1[4][4], pv2[4][4], pvm2[4][4], pvm3[4][4], pvm4[4][4];
    #pragma unroll
    for (int f = 0; f < 4; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) { pvm[f][e] = 0.f; pv1[f][e] = 0.f; pv2[f][e] = 0.f; pvm2[f][e] = 0.f; pvm3[f][e] = 0.f; pvm4[f][e] = 0.f; }

    int n_sink_tiles = (ns + AWS_KTILE - 1) / AWS_KTILE;
    int wlo = row0 - ws + 1;
    if (wlo < 0) wlo = 0;
    int whi = row0 + AWS_QROWS - 1;
    if (whi > M - 1) whi = M - 1;
    int n_win_tiles = (whi - wlo + 1 + AWS_KTILE - 1) / AWS_KTILE;
    for (int tile = 0; tile < n_sink_tiles + n_win_tiles; tile++) {
        int kbase, tn;
        bool sink_tile = tile < n_sink_tiles;
        if (sink_tile) {
            kbase = tile * AWS_KTILE;
            tn = ns - kbase; if (tn < 0) tn = 0; if (tn > AWS_KTILE) tn = AWS_KTILE;
        } else {
            kbase = wlo + (tile - n_sink_tiles) * AWS_KTILE;
            int kend = whi + 1;
            tn = kend - kbase; if (tn < 0) tn = 0; if (tn > AWS_KTILE) tn = AWS_KTILE;
        }
        for (int idx = tid; idx < AWS_KTILE * AWS_D; idx += 512) {
            int r = idx / AWS_D, c = idx % AWS_D;
            int pos = kbase + r;
            float v = 0.f;
            if (r < tn && pos < M) v = K[(size_t)pos * AWS_D + c];
            sKV[r * AWS_D + c] = v;
        }
        __syncthreads();
        // QK phase: 6-call split (hi/lo + lo sub-split)
        {
            float c0[2][4], c1[2][4], c2[2][4], c3[2][4], c4[2][4], c5[2][4];
            #pragma unroll
            for (int nh = 0; nh < 2; nh++)
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    c0[nh][e] = 0.f; c1[nh][e] = 0.f; c2[nh][e] = 0.f;
                    c3[nh][e] = 0.f; c4[nh][e] = 0.f; c5[nh][e] = 0.f;
                }
            #pragma unroll
            for (int ks = 0; ks < 16; ks++) {
                float a_raw[4], b_raw[2][2];
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    a_raw[r] = sQ[(wt * 16 + g + 8 * (r & 1)) * AWS_D + ks * 8 + t + 4 * (r >> 1)];
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    b_raw[nh][0] = sKV[(kr * 16 + nh * 8 + g) * AWS_D + ks * 8 + t];
                    b_raw[nh][1] = sKV[(kr * 16 + nh * 8 + g) * AWS_D + ks * 8 + t + 4];
                }
                float ah[4], al[4], alh[4], all_[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    ah[e] = aws_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e];
                    alh[e] = aws_to_tf32(al[e]); all_[e] = al[e] - alh[e];
                }
                float bh[2][2], bl[2][2], blh[2][2], bll[2][2];
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        bh[nh][e] = aws_to_tf32(b_raw[nh][e]); bl[nh][e] = b_raw[nh][e] - bh[nh][e];
                        blh[nh][e] = aws_to_tf32(bl[nh][e]); bll[nh][e] = bl[nh][e] - blh[nh][e];
                    }
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    aws_mma_tf32(c0[nh], ah, bh[nh], c0[nh]);
                    aws_mma_tf32(c1[nh], ah, bl[nh], c1[nh]);
                    aws_mma_tf32(c2[nh], al, bh[nh], c2[nh]);
                    aws_mma_tf32(c3[nh], alh, blh[nh], c3[nh]);
                    aws_mma_tf32(c4[nh], alh, bll[nh], c4[nh]);
                    aws_mma_tf32(c5[nh], all_, blh[nh], c5[nh]);
                }
            }
            #pragma unroll
            for (int nh = 0; nh < 2; nh++) {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    int row = wt * 16 + g + 8 * (e >> 1);
                    int kcol = kr * 16 + nh * 8 + 2 * t + (e & 1);
                    int gi = row0 + row;
                    int pos = kbase + kcol;
                    float v = (c0[nh][e] + c1[nh][e] + c2[nh][e] +
                               c3[nh][e] + c4[nh][e] + c5[nh][e]) * scale;
                    bool allowed = false;
                    if (sink_tile) {
                        allowed = (pos < ns) && (gi < M) && (pos <= gi);
                    } else {
                        int s1end = ns < gi + 1 ? ns : gi + 1;
                        int wstart = gi - ws + 1;
                        if (wstart < s1end) wstart = s1end;
                        allowed = (gi < M) && (pos <= gi) && (pos >= wstart);
                    }
                    sSc[row * AWS_KTILE + kcol] = allowed ? v : -INFINITY;
                }
            }
        }
        __syncthreads();
        for (int rr = tid; rr < AWS_QROWS; rr += 512) {
            float* sc = sSc + rr * AWS_KTILE;
            float m0 = sM[rr];
            float mx = m0;
            for (int kk = 0; kk < AWS_KTILE; kk++) mx = fmaxf(mx, sc[kk]);
            float sum = 0.f;
            for (int kk = 0; kk < AWS_KTILE; kk++) {
                float e = __expf(sc[kk] - mx);
                sc[kk] = e;
                sum += e;
            }
            float rs = (m0 == -INFINITY) ? 0.f : __expf(m0 - mx);
            sM[rr] = mx;
            sL[rr] = sL[rr] * rs + sum;
            sRs[rr] = rs;
        }
        __syncthreads();
        {
            float rs0 = sRs[wt * 16 + g];
            float rs1 = sRs[wt * 16 + g + 8];
            #pragma unroll
            for (int f = 0; f < 4; f++) {
                pvm[f][0] *= rs0; pvm[f][1] *= rs0; pvm[f][2] *= rs1; pvm[f][3] *= rs1;
                pv1[f][0] *= rs0; pv1[f][1] *= rs0; pv1[f][2] *= rs1; pv1[f][3] *= rs1;
                pv2[f][0] *= rs0; pv2[f][1] *= rs0; pv2[f][2] *= rs1; pv2[f][3] *= rs1;
            }
        }
        __syncthreads();
        for (int idx = tid; idx < AWS_KTILE * AWS_D; idx += 512) {
            int r = idx / AWS_D, c = idx % AWS_D;
            int pos = kbase + r;
            float v = 0.f;
            if (r < tn && pos < M) v = V[(size_t)pos * AWS_D + c];
            sKV[c * AWS_KTILE + r] = v;
        }
        __syncthreads();
        // PV phase: 6-call split
        {
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4];
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    a_raw[r] = sSc[(wt * 16 + g + 8 * (r & 1)) * AWS_KTILE + ks * 8 + t + 4 * (r >> 1)];
                float ah[4], al[4], alh[4], all_[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    ah[e] = aws_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e];
                    alh[e] = aws_to_tf32(al[e]); all_[e] = al[e] - alh[e];
                }
                #pragma unroll
                for (int df = 0; df < 4; df++) {
                    int dim = kr * 32 + df * 8 + g;
                    float b_raw[2];
                    b_raw[0] = sKV[dim * AWS_KTILE + ks * 8 + t];
                    b_raw[1] = sKV[dim * AWS_KTILE + ks * 8 + t + 4];
                    float bh[2], bl[2], blh[2], bll[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        bh[e] = aws_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e];
                        blh[e] = aws_to_tf32(bl[e]); bll[e] = bl[e] - blh[e];
                    }
                    aws_mma_tf32(pvm[df], ah, bh, pvm[df]);
                    aws_mma_tf32(pv1[df], ah, bl, pv1[df]);
                    aws_mma_tf32(pv2[df], al, bh, pv2[df]);
                    aws_mma_tf32(pvm2[df], alh, blh, pvm2[df]);
                    aws_mma_tf32(pvm3[df], alh, bll, pvm3[df]);
                    aws_mma_tf32(pvm4[df], all_, blh, pvm4[df]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int df = 0; df < 4; df++) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int row = wt * 16 + g + 8 * (e >> 1);
            int dim = kr * 32 + df * 8 + 2 * t + (e & 1);
            int gi = row0 + row;
            if (gi < M) {
                float L = sL[row];
                float acc = pvm[df][e] + pv1[df][e] + pv2[df][e] +
                           pvm2[df][e] + pvm3[df][e] + pvm4[df][e];
                out[(size_t)gi * AWS_D + dim] = acc / L;
            }
        }
    }
}

int main() {
    const int M = 5000, d = 128, ns = 4, ws = 1024;
    size_t n = (size_t)M * d;
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> Q(n), K(n), V(n);
    for (auto& v : Q) v = u(rng);
    for (auto& v : K) v = u(rng);
    for (auto& v : V) v = u(rng);
    float *dQ, *dK, *dV, *dO;
    cudaMalloc(&dQ, n * 4); cudaMalloc(&dK, n * 4); cudaMalloc(&dV, n * 4); cudaMalloc(&dO, n * 4);
    cudaMemcpy(dQ, Q.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dK, K.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V.data(), n * 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b2;
    cudaEventCreate(&a); cudaEventCreate(&b2);
    const int iters = 20;
    auto time = [&](const char* name, auto&& launch) {
        for (int w = 0; w < 3; w++) launch();
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) launch();
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        float ms;
        cudaEventElapsedTime(&ms, a, b2);
        printf("%-44s %.4f ms\n", name, ms / iters);
    };
    time("v0 warp-per-row __ldg (baseline)", [&]() {
        sa_ldg_kernel<<<(M + 7) / 8, 256>>>(dQ, dK, dV, dO, M, d, ns, ws);
    });
    time("vT tensor flash 6-call 3xTF32", [&]() {
        static bool done = false;
        const size_t smem_bytes = (size_t)(AWS_QROWS * AWS_D + AWS_KTILE * AWS_D +
                                          AWS_QROWS * AWS_KTILE + 3 * AWS_QROWS) * 4;
        if (!done) {
            cudaFuncSetAttribute(aws_tensor_kernel_benchv,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int)smem_bytes);
            done = true;
        }
        float scale = rsqrtf((float)AWS_D);
        dim3 grid((M + AWS_QROWS - 1) / AWS_QROWS);
        aws_tensor_kernel_benchv<<<grid, 512, smem_bytes>>>(dQ, dK, dV, dO, M, ns, ws, scale);
    });
    {
        std::vector<float> o0(n), oT(n);
        sa_ldg_kernel<<<(M + 7) / 8, 256>>>(dQ, dK, dV, dO, M, d, ns, ws);
        cudaDeviceSynchronize();
        cudaMemcpy(o0.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        const size_t smem_bytes = (size_t)(AWS_QROWS * AWS_D + AWS_KTILE * AWS_D +
                                          AWS_QROWS * AWS_KTILE + 3 * AWS_QROWS) * 4;
        cudaFuncSetAttribute(aws_tensor_kernel_benchv,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        float scale = rsqrtf((float)AWS_D);
        dim3 grid((M + AWS_QROWS - 1) / AWS_QROWS);
        aws_tensor_kernel_benchv<<<grid, 512, smem_bytes>>>(dQ, dK, dV, dO, M, ns, ws, scale);
        cudaDeviceSynchronize();
        cudaMemcpy(oT.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        double maxd = 0; long bad = 0; double worstRatio = 0;
        for (size_t j = 0; j < n; j++) {
            double ref = o0[j];
            double tol = 1e-5 + 1e-5 * fabs(ref);
            double diff = fabs((double)oT[j] - ref);
            if (!(diff <= tol)) bad++;
            if (diff / tol > worstRatio) worstRatio = diff / tol;
            if (diff > maxd) maxd = diff;
        }
        printf("vT vs v0(fp32 baseline): max diff %.3e, cells over bar: %ld / %zu, worst ratio %.4f\n",
               maxd, bad, n, worstRatio);
    }
    return 0;
}
