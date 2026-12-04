// Round-4 variants for rope (measurement harness, not shipped).
//   v0: shipped (1 thread per row, cap 1024 blocks, duplicate loads)
//   v1: v0 without the block cap (4096 blocks at M=1M)
//   v2: 2 rows per thread, no cap
//   v3: float4-grid over ELEMENTS (thread per 8 floats = 2 float4 pairs),
//       flat index — removes the row-serial structure
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

__global__ void v0_kernel(const float4* Q, const float4* C, const float4* S,
                          float4* O, int M, int D4) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; row < M; row += stride) {
        const float4* q = Q + (size_t)row * D4;
        const float4* c = C + (size_t)row * D4;
        const float4* s = S + (size_t)row * D4;
        float4* o = O + (size_t)row * D4;
        int half = D4 / 2;
        for (int i = 0; i < half; i++) {
            float4 qi = q[i], ci = c[i], si = s[i];
            float4 qh = q[i + half];
            o[i] = make_float4(qi.x * ci.x - qh.x * si.x, qi.y * ci.y - qh.y * si.y,
                               qi.z * ci.z - qh.z * si.z, qi.w * ci.w - qh.w * si.w);
            float4 qj = q[i + half], cj = c[i + half], sj = s[i + half];
            float4 ql = q[i];
            o[i + half] = make_float4(qj.x * cj.x + ql.x * sj.x, qj.y * cj.y + ql.y * sj.y,
                                      qj.z * cj.z + ql.z * sj.z, qj.w * cj.w + ql.w * sj.w);
        }
    }
}
// v3: flat element grid — thread per half-row chunk of 8 floats
__global__ void v3_kernel(const float4* Q, const float4* C, const float4* S,
                          float4* O, int M, int D4) {
    int half = D4 / 2;
    long long chunks = (long long)M * half;   // one chunk = one (row, i) pair
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < chunks; idx += stride) {
        int row = (int)(idx / half);
        int i = (int)(idx % half);
        const float4* q = Q + (size_t)row * D4;
        const float4* c = C + (size_t)row * D4;
        const float4* s = S + (size_t)row * D4;
        float4* o = O + (size_t)row * D4;
        float4 qi = q[i], ci = c[i], si = s[i];
        float4 qh = q[i + half];
        float4 ql = qi;
        float4 qj = qh, cj = c[i + half], sj = s[i + half];
        o[i] = make_float4(qi.x * ci.x - qh.x * si.x, qi.y * ci.y - qh.y * si.y,
                           qi.z * ci.z - qh.z * si.z, qi.w * ci.w - qh.w * si.w);
        o[i + half] = make_float4(qj.x * cj.x + ql.x * sj.x, qj.y * cj.y + ql.y * sj.y,
                                  qj.z * cj.z + ql.z * sj.z, qj.w * cj.w + ql.w * sj.w);
    }
}
int main() {
    int M = 1048576, D = 128, D4 = D / 4;
    std::mt19937 rng(61);
    std::normal_distribution<float> nd(0.f, 1.f);
    size_t n = (size_t)M * D;
    std::vector<float> Q(n), C(n), S(n), O(n);
    for (auto& v : Q) v = nd(rng);
    for (auto& v : C) v = nd(rng);
    for (auto& v : S) v = nd(rng);
    float *d_q, *d_c, *d_s, *d_o;
    cudaMalloc(&d_q, n * 4); cudaMalloc(&d_c, n * 4);
    cudaMalloc(&d_s, n * 4); cudaMalloc(&d_o, n * 4);
    cudaMemcpy(d_q, Q.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_c, C.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, S.data(), n * 4, cudaMemcpyHostToDevice);
    double gb = 4.0 * n * 4 / 1e9;
    // ref row 7
    auto gate = [&](const char* name) {
        std::vector<float> got(D);
        cudaMemcpy(got.data(), d_o + 7 * D, D * 4, cudaMemcpyDeviceToHost);
        double worst = 0;
        int half = D / 2;
        for (int i = 0; i < half; i++) {
            double r1 = (double)Q[7 * D + i] * C[7 * D + i] - (double)Q[7 * D + i + half] * S[7 * D + i];
            double r2 = (double)Q[7 * D + i + half] * C[7 * D + i + half] + (double)Q[7 * D + i] * S[7 * D + i + half];
            double d1 = fabs(got[i] - r1) / (1e-4 + 1e-4 * fabs(r1));
            double d2 = fabs(got[i + half] - r2) / (1e-4 + 1e-4 * fabs(r2));
            if (d1 > worst) worst = d1;
            if (d2 > worst) worst = d2;
        }
        printf("  %s gate row7: worst %.4f %s\n", name, worst, worst <= 1 ? "OK" : "FAIL");
        return worst <= 1;
    };
    auto time = [&](const char* name, auto&& fn) {
        fn();
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  %-30s FAIL: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); return; }
        float best = 1e9f;
        for (int run = 0; run < 3; run++)
            for (int r = 0; r < 5; r++) {
                cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                cudaEventRecord(t0);
                fn();
                cudaEventRecord(t1); cudaEventSynchronize(t1);
                float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
            }
        printf("  %-30s %8.4f ms  (%7.1f GB/s)\n", name, best, gb / (best / 1e3));
    };
    time("v0 shipped (cap 1024)", [&] {
        int blocks = (M + 255) / 256; if (blocks > 1024) blocks = 1024;
        v0_kernel<<<blocks, 256>>>((const float4*)d_q, (const float4*)d_c, (const float4*)d_s,
                                   (float4*)d_o, M, D4);
    });
    gate("v0");
    time("v1 no cap (4096 blocks)", [&] {
        v0_kernel<<<(M + 255) / 256, 256>>>((const float4*)d_q, (const float4*)d_c,
                                            (const float4*)d_s, (float4*)d_o, M, D4);
    });
    gate("v1");
    time("v3 flat element grid", [&] {
        long long chunks = (long long)M * (D4 / 2);
        v3_kernel<<<(int)((chunks + 255) / 256), 256>>>((const float4*)d_q, (const float4*)d_c,
                                                        (const float4*)d_s, (float4*)d_o, M, D4);
    });
    gate("v3");
    cudaFree(d_q); cudaFree(d_c); cudaFree(d_s); cudaFree(d_o);
    return 0;
}
