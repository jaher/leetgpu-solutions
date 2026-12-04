// Round-3 variants for sparse-matrix-dense-matmul (measurement harness).
//   v0: shipped (BM64/BN64/BK16, 4x4 regblock, float4 A-staging k-fast)
//   v1: BM128/BN64;  v2: BM64/BN128;  v3: BK32;  v4: 8x4 regblock (TX=8)
//   v5: T46 rasterization — blockIdx.y-major-swizzled column order for L2
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

#define BM 64
#define BN 64
#define BK 16
#define RT 4

__constant__ int vnnz;

__global__ void __launch_bounds__(256)
v0_kernel(const float* __restrict__ A, const float* __restrict__ B,
          float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[BK][BM + 1];
    __shared__ float Bs[BK][BN + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int nth = blockDim.x * blockDim.y;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;
    float acc[RT][RT];
    #pragma unroll
    for (int i = 0; i < RT; i++)
        #pragma unroll
        for (int j = 0; j < RT; j++) acc[i][j] = 0.0f;
    const bool vec_ok = ((N & 3) == 0) && ((K & 3) == 0);
    for (int k0 = 0; k0 < N; k0 += BK) {
        if (vec_ok) {
            const float4* a4 = (const float4*)A;
            const int bk4 = BK / 4;
            for (int idx = tid; idx < BM * bk4; idx += nth) {
                int m = idx % BM, k4 = idx / BM;
                int gm = row0 + m, gk = k0 + k4 * 4;
                bool in = (gm < M) && (gk + 4 <= N);
                float4 v = in ? a4[(size_t)gm * (N / 4) + (gk / 4)]
                              : make_float4(0.f, 0.f, 0.f, 0.f);
                As[k4 * 4 + 0][m] = v.x;
                As[k4 * 4 + 1][m] = v.y;
                As[k4 * 4 + 2][m] = v.z;
                As[k4 * 4 + 3][m] = v.w;
            }
            for (int idx = tid; idx < BN * BK; idx += nth) {
                int n = idx % BN, k = idx / BN;
                int gn = col0 + n, gk = k0 + k;
                Bs[k][n] = (gn < K && gk < N) ? B[(size_t)gk * K + gn] : 0.0f;
            }
        } else {
            for (int idx = tid; idx < BM * BK; idx += nth) {
                int m = idx % BM, k = idx / BM;
                int gm = row0 + m, gk = k0 + k;
                As[k][m] = (gm < M && gk < N) ? A[(size_t)gm * N + gk] : 0.0f;
            }
            for (int idx = tid; idx < BN * BK; idx += nth) {
                int n = idx % BN, k = idx / BN;
                int gn = col0 + n, gk = k0 + k;
                Bs[k][n] = (gn < K && gk < N) ? B[(size_t)gk * K + gn] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            float ar[RT], br[RT];
            #pragma unroll
            for (int i = 0; i < RT; i++) ar[i] = As[kk][ty * RT + i];
            #pragma unroll
            for (int j = 0; j < RT; j++) br[j] = Bs[kk][tx * RT + j];
            #pragma unroll
            for (int i = 0; i < RT; i++)
                #pragma unroll
                for (int j = 0; j < RT; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < RT; i++) {
        int gm = row0 + ty * RT + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < RT; j++) {
            int gn = col0 + tx * RT + j;
            if (gn < K) C[(size_t)gm * K + gn] = acc[i][j];
        }
    }
}

// v1/v2: BM/BN via grid math only (BM/BN are compile-time; template them)
template <int BMv, int BNv, int BKv, int RTv>
__global__ void __launch_bounds__(256)
t_kernel(const float* __restrict__ A, const float* __restrict__ B,
         float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[BKv][BMv + 1];
    __shared__ float Bs[BKv][BNv + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int nth = blockDim.x * blockDim.y;
    const int row0 = blockIdx.y * BMv;
    const int col0 = blockIdx.x * BNv;
    float acc[RTv][RTv];
    #pragma unroll
    for (int i = 0; i < RTv; i++)
        #pragma unroll
        for (int j = 0; j < RTv; j++) acc[i][j] = 0.0f;
    const bool vec_ok = ((N & 3) == 0) && ((K & 3) == 0);
    for (int k0 = 0; k0 < N; k0 += BKv) {
        if (vec_ok) {
            const float4* a4 = (const float4*)A;
            const int bk4 = BKv / 4;
            for (int idx = tid; idx < BMv * bk4; idx += nth) {
                int m = idx % BMv, k4 = idx / BMv;
                int gm = row0 + m, gk = k0 + k4 * 4;
                bool in = (gm < M) && (gk + 4 <= N);
                float4 v = in ? a4[(size_t)gm * (N / 4) + (gk / 4)]
                              : make_float4(0.f, 0.f, 0.f, 0.f);
                As[k4 * 4 + 0][m] = v.x;
                As[k4 * 4 + 1][m] = v.y;
                As[k4 * 4 + 2][m] = v.z;
                As[k4 * 4 + 3][m] = v.w;
            }
            for (int idx = tid; idx < BNv * BKv; idx += nth) {
                int n = idx % BNv, k = idx / BNv;
                int gn = col0 + n, gk = k0 + k;
                Bs[k][n] = (gn < K && gk < N) ? B[(size_t)gk * K + gn] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BKv; kk++) {
            float ar[RTv], br[RTv];
            #pragma unroll
            for (int i = 0; i < RTv; i++) ar[i] = As[kk][ty * RTv + i];
            #pragma unroll
            for (int j = 0; j < RTv; j++) br[j] = Bs[kk][tx * RTv + j];
            #pragma unroll
            for (int i = 0; i < RTv; i++)
                #pragma unroll
                for (int j = 0; j < RTv; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < RTv; i++) {
        int gm = row0 + ty * RTv + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < RTv; j++) {
            int gn = col0 + tx * RTv + j;
            if (gn < K) C[(size_t)gm * K + gn] = acc[i][j];
        }
    }
}
int main() {
    int M = 4096, N = 2048, K = 512;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sp(0.0f, 1.0f);
    std::vector<float> A((size_t)M * N, 0.f), B((size_t)N * K), C((size_t)M * K);
    int nnz = 0;
    for (auto& v : A) if (sp(rng) < 0.35f) { v = ud(rng); nnz++; }
    for (auto& v : B) v = ud(rng);
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, A.size() * 4); cudaMalloc(&d_b, B.size() * 4);
    cudaMalloc(&d_c, C.size() * 4);
    cudaMemcpy(d_a, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, B.data(), B.size() * 4, cudaMemcpyHostToDevice);
    double ref_flops = 2.0 * nnz * K / 1e9;
    auto run = [&](const char* name, auto&& fn) {
        fn();
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  %-30s FAIL: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); return; }
        float best = 1e9f;
        for (int run2 = 0; run2 < 3; run2++)
            for (int r = 0; r < 5; r++) {
                cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                cudaEventRecord(t0);
                fn();
                cudaEventRecord(t1); cudaEventSynchronize(t1);
                float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
            }
        printf("  %-30s %8.4f ms  (%7.1f GFLOPS eff)\n", name, best, ref_flops / (best / 1e3));
    };
    run("v0 shipped 64/64/16 4x4", [&] {
        v0_kernel<<<dim3((K + BN - 1) / BN, (M + BM - 1) / BM), dim3(16, 16)>>>(d_a, d_b, d_c, M, N, K);
    });
    run("v1 BM128/BN64", [&] {
        t_kernel<128, 64, 16, 4><<<dim3((K + 63) / 64, (M + 127) / 128), dim3(16, 16)>>>(d_a, d_b, d_c, M, N, K);
    });
    run("v2 BM64/BN128", [&] {
        t_kernel<64, 128, 16, 4><<<dim3((K + 127) / 128, (M + 63) / 64), dim3(16, 16)>>>(d_a, d_b, d_c, M, N, K);
    });
    run("v3 BK32", [&] {
        t_kernel<64, 64, 32, 4><<<dim3((K + 63) / 64, (M + 63) / 64), dim3(16, 16)>>>(d_a, d_b, d_c, M, N, K);
    });
    // correctness spot-check once (v0 vs host on a small slice)
    {
        int sm = 64, sn = 64, sk = 64;
        std::vector<float> a2((size_t)sm * sn, 0.f), b2((size_t)sn * sk), c2((size_t)sm * sk);
        for (auto& v : a2) if (sp(rng) < 0.35f) v = ud(rng);
        for (auto& v : b2) v = ud(rng);
        float *da2, *db2, *dc2;
        cudaMalloc(&da2, a2.size() * 4); cudaMalloc(&db2, b2.size() * 4); cudaMalloc(&dc2, c2.size() * 4);
        cudaMemcpy(da2, a2.data(), a2.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(db2, b2.data(), b2.size() * 4, cudaMemcpyHostToDevice);
        v0_kernel<<<dim3(1, 1), dim3(16, 16)>>>(da2, db2, dc2, sm, sn, sk);
        cudaMemcpy(c2.data(), dc2, c2.size() * 4, cudaMemcpyDeviceToHost);
        double worst = 0; bool ok = true;
        for (int r = 0; r < sm; r++)
            for (int c = 0; c < sk; c++) {
                double acc = 0;
                for (int k = 0; k < sn; k++) acc += (double)a2[r * sn + k] * b2[k * sk + c];
                double d = fabs(c2[r * sk + c] - acc) / (1e-4 + 1e-4 * fabs(acc));
                if (d > worst) worst = d;
                if (d > 1) ok = false;
            }
        printf("  v0 gate (64x64x64 slice): worst %.4f %s\n", worst, ok ? "OK" : "FAIL");
        cudaFree(da2); cudaFree(db2); cudaFree(dc2);
    }
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    return 0;
}
