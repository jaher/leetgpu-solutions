// Perf: Decaying Causal Attention — upstream perf shape N=4096, D=64,
// gamma=0.9. Two GEMM-shaped passes (~4.3 GFLOP) + a 67MB score buffer.
// Variants:
//   v1: two kernels — scores one-thread-per-(n,m), PV one-thread-per-(n,d)
//   v2: fused per-row-block: block per 32-row tile, scores in smem chunks,
//       PV accumulated in registers (no score buffer, single kernel)
//   v3: v1 with float4 in the PV kernel (D=64 → 16 float4 slices)
//   v4: fully fused register-blocked double GEMM — score tile in registers
//       (4x4/thread, k-chunked staging), mask+decay in-register, O in
//       registers (shipped)
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

__global__ void ds_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                          float* __restrict__ S, int N, int D, float inv_scale, float gamma) {
    long long total = (long long)N * N;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        int n = (int)(i / N);
        int m = (int)(i % N);
        const float* qrow = Q + (size_t)n * D;
        const float* krow = K + (size_t)m * D;
        float acc = 0.0f;
        for (int d = 0; d < D; d++) acc += qrow[d] * krow[d];
        S[i] = (m > n) ? 0.0f : acc * inv_scale * powf(gamma, (float)(n - m));
    }
}

__global__ void bench_pv_kernel(const float* __restrict__ S, const float* __restrict__ V,
                          float* __restrict__ output, int N, int D) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * D;
    if (i >= total) return;
    int n = (int)(i / D);
    int d = (int)(i % D);
    const float* srow = S + (long long)n * N;
    float acc = 0.0f;
    for (int m = 0; m <= n; m++) acc += srow[m] * V[(size_t)m * D + d];
    output[i] = acc;
}

// v3: PV with float4 over d
__global__ void pv_f4_kernel(const float* __restrict__ S, const float* __restrict__ V,
                             float* __restrict__ output, int N, int D) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * (D / 4);
    if (i >= total) return;
    int n = (int)(i / (D / 4));
    int d4 = (int)(i % (D / 4));
    const float* srow = S + (long long)n * N;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    const float4* V4 = (const float4*)V;
    for (int m = 0; m <= n; m++) {
        float s = srow[m];
        float4 vv = V4[(size_t)m * (D / 4) + d4];
        acc.x += s * vv.x;
        acc.y += s * vv.y;
        acc.z += s * vv.z;
        acc.w += s * vv.w;
    }
    float4* o4 = (float4*)output;
    o4[(size_t)n * (D / 4) + d4] = acc;
}

// v2: fused — block per 32-row tile; key chunks of 32 staged in smem;
// score tile computed per chunk, PV accumulated in registers
#define RR2 32
#define CK2 32
__global__ void fused_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                             const float* __restrict__ V, float* __restrict__ output, int N, int D,
                             float inv_scale, float gamma) {
    __shared__ float s_s[RR2][CK2];
    __shared__ float s_v[CK2][64];  // D <= 64 supported
    int row_base = blockIdx.x * RR2;
    int tid = threadIdx.x;
    int n_d = D < 64 ? D : 64;

    // register accumulators: thread owns (row = tid/8, d4 = tid%8)
    int my_r = tid / 8;      // 0..3 (4 rows per thread with 32-row tile? no:
    // 256 threads / 32 rows = 8 threads per row; each owns D/8 = 8 floats
    // for D=64. Redo: my_r = tid/8 in 0..31, slice = tid%8 → 8 floats of D
    int sl0 = (tid % 8) * (n_d / 8);
    float acc[8];
    for (int u = 0; u < 8; u++) acc[u] = 0.f;
    int my_n = row_base + my_r;

    for (int kt = 0; kt <= my_n; kt += CK2) {
        // stage V chunk
        for (int part = tid; part < CK2 * (n_d / 4); part += blockDim.x) {
            int kk = part / (n_d / 4), d4 = part % (n_d / 4);
            int m = kt + kk;
            float4 vv = (m < N) ? *((const float4*)(V + (size_t)m * D) + d4)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
            *((float4*)&s_v[kk][d4 * 4]) = vv;
        }
        // scores for rows row_base..row_base+31, keys kt..kt+31
        for (int part = tid; part < RR2 * CK2; part += blockDim.x) {
            int r = part / CK2, kk = part % CK2;
            int n = row_base + r;
            int m = kt + kk;
            float s = 0.f;
            if (n < N && m <= n) {
                const float* qrow = Q + (size_t)n * D;
                const float* krow = K + (size_t)m * D;
                for (int d = 0; d < D; d++) s += qrow[d] * krow[d];
                s = s * inv_scale * powf(gamma, (float)(n - m));
            }
            s_s[r][kk] = s;
        }
        __syncthreads();
        // PV accumulate: rows my_r, slices sl0..sl0+7
        if (my_n < N) {
            for (int kk = 0; kk < CK2; kk++) {
                float s = s_s[my_r][kk];
                for (int u = 0; u < 8; u++) {
                    int d = sl0 + u;
                    if (d < n_d) acc[u] += s * s_v[kk][d];
                }
            }
        }
        __syncthreads();
    }
    if (my_n < N) {
        for (int u = 0; u < 8; u++) {
            int d = sl0 + u;
            if (d < n_d) output[(size_t)my_n * D + d] = acc[u];
        }
    }
}

// v4: fully fused register-blocked double GEMM (the shipped design):
// score tile in registers (4x4/thread, k-chunked staging), mask+decay
// in-register, O accumulated in registers. Replaces the separate score
// buffer entirely.
#define RRF 64
#define CKF 64
#define KDF 16

__global__ void bench_fused_rb_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                const float* __restrict__ V, float* __restrict__ output, int N,
                                int D, float inv_scale, float gamma) {
    extern __shared__ float dyn[];
    float* s_a = dyn;
    float* s_b = s_a + RRF * KDF;
    float* s_v = s_b + KDF * CKF;
    float* s_s = s_v + CKF * D;
    int row_base = blockIdx.x * RRF;
    int tid = threadIdx.x;
    const int n_d4 = D / 4;
    const int stx = tid / 16;
    const int sty = tid % 16;
    const int r0 = stx * 4;
    float sacc[4][4];
    for (int u = 0; u < 4; u++)
        for (int v2 = 0; v2 < 4; v2++) sacc[u][v2] = 0.f;
    const int orow = tid / 4;
    const int osl = tid % 4;
    float oac[4][4];
    for (int u = 0; u < 4; u++)
        for (int v2 = 0; v2 < 4; v2++) oac[u][v2] = 0.f;
    const int my_n = row_base + orow;
    for (int kt = 0; kt < N; kt += CKF) {
        for (int part = tid; part < CKF * n_d4; part += blockDim.x) {
            int kk = part / n_d4, d4 = part % n_d4;
            int m = kt + kk;
            float4 vv = (m < N) ? *((const float4*)(V + (size_t)m * D) + d4)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
            *((float4*)(s_v + kk * D) + d4) = vv;
        }
        for (int d0 = 0; d0 < D; d0 += KDF) {
            for (int part = tid; part < RRF * KDF; part += blockDim.x) {
                int r = part / KDF, dd = part % KDF;
                int n = row_base + r;
                s_a[r * KDF + dd] = (n < N && d0 + dd < D) ? Q[(size_t)n * D + d0 + dd] : 0.f;
            }
            for (int part = tid; part < KDF * CKF; part += blockDim.x) {
                int dd = part / CKF, kk = part % CKF;
                int m = kt + kk;
                s_b[dd * CKF + kk] = (m < N && d0 + dd < D) ? K[(size_t)m * D + d0 + dd] : 0.f;
            }
            __syncthreads();
            for (int dd = 0; dd < KDF; dd++) {
                float ar[4], br[4];
                for (int u = 0; u < 4; u++) ar[u] = s_a[(r0 + u) * KDF + dd];
                for (int v2 = 0; v2 < 4; v2++) br[v2] = s_b[dd * CKF + sty * 4 + v2];
                for (int u = 0; u < 4; u++)
                    for (int v2 = 0; v2 < 4; v2++) sacc[u][v2] += ar[u] * br[v2];
            }
            __syncthreads();
        }
        for (int u = 0; u < 4; u++)
            for (int v2 = 0; v2 < 4; v2++) {
                int n = row_base + r0 + u;
                int m = kt + sty * 4 + v2;
                float val = 0.f;
                if (n < N && m < N && m <= n)
                    val = sacc[u][v2] * inv_scale * powf(gamma, (float)(n - m));
                s_s[(r0 + u) * CKF + sty * 4 + v2] = val;
                sacc[u][v2] = 0.f;
            }
        __syncthreads();
        if (my_n < N) {
            for (int kk = 0; kk < CKF; kk++) {
                float s = s_s[orow * CKF + kk];
                for (int sl = 0; sl < 4; sl++) {
                    int d4 = osl * 4 + sl;
                    if (d4 >= n_d4) break;
                    float* a4 = oac[sl];
                    const float* vv = s_v + kk * D + d4 * 4;
                    a4[0] += s * vv[0];
                    a4[1] += s * vv[1];
                    a4[2] += s * vv[2];
                    a4[3] += s * vv[3];
                }
            }
        }
        __syncthreads();
    }
    if (my_n < N) {
        for (int sl = 0; sl < 4; sl++) {
            int d4 = osl * 4 + sl;
            if (d4 >= n_d4) break;
            float4 o = make_float4(oac[sl][0], oac[sl][1], oac[sl][2], oac[sl][3]);
            *((float4*)(output + (size_t)my_n * D) + d4) = o;
        }
    }
}


int main() {
    const int N = 4096, D = 64;
    float gamma = 0.9f;
    size_t n = (size_t)N * D;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> Q(n), K(n), V(n);
    for (auto& v : Q) v = nd(rng);
    for (auto& v : K) v = nd(rng);
    for (auto& v : V) v = nd(rng);
    float *dQ, *dK, *dV, *dO, *dS;
    cudaMalloc(&dQ, n * 4);
    cudaMalloc(&dK, n * 4);
    cudaMalloc(&dV, n * 4);
    cudaMalloc(&dO, n * 4);
    cudaMalloc(&dS, (size_t)N * N * 4);
    cudaMemcpy(dQ, Q.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dK, K.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V.data(), n * 4, cudaMemcpyHostToDevice);
    float inv_scale = 1.0f / sqrtf((float)D);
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
        printf("%-46s %.4f ms\n", name, ms / iters);
    };
    auto v1 = [&](int) {
        ds_kernel<<<65535, 256>>>(dQ, dK, dS, N, D, inv_scale, gamma);
        bench_pv_kernel<<<(int)((n + 255) / 256), 256>>>(dS, dV, dO, N, D);
    };
    time("v1 two-kernel", v1);
    time("v3 two-kernel + float4 PV", [&](int) {
        ds_kernel<<<65535, 256>>>(dQ, dK, dS, N, D, inv_scale, gamma);
        pv_f4_kernel<<<(int)(((long long)N * D / 4 + 255) / 256), 256>>>(dS, dV, dO, N, D);
    });
    time("v2 fused per-row-block", [&](int) {
        fused_kernel<<<(N + RR2 - 1) / RR2, 256>>>(dQ, dK, dV, dO, N, D, inv_scale, gamma);
    });
    
    {
        size_t smem = (size_t)(RRF + CKF) * KDF * 4 + (size_t)CKF * D * 4 +
                      (size_t)RRF * CKF * 4;
        cudaFuncSetAttribute(bench_fused_rb_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem);
        time("v4 fused regblock 64x64 (shipped)", [&](int) {
            bench_fused_rb_kernel<<<N / RRF, 256, smem>>>(dQ, dK, dV, dO, N, D, inv_scale, gamma);
        });
    }
// cross-check
    {
        std::vector<float> o1(n), o2(n);
        v1(0);
        cudaDeviceSynchronize();
        cudaMemcpy(o1.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        fused_kernel<<<(N + RR2 - 1) / RR2, 256>>>(dQ, dK, dV, dO, N, D, inv_scale, gamma);
        cudaDeviceSynchronize();
        cudaMemcpy(o2.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        float maxd = 0;
        for (size_t j = 0; j < n; j++) maxd = fmaxf(maxd, fabsf(o1[j] - o2[j]));
        printf("v1 vs v2 max diff: %g\n", maxd);
    }
    return 0;
}
