// Variant bench for 2d-convolution (measurement harness, not shipped).
//   v0: shipped 4x4 register tile (templated 15x15 path)
//   v1: 4x8 register tile (templated)
//   v2: 8x4 register tile (templated)
// All read taps from __constant__ (shipped design); the symbol-upload
// caching question is measured separately in the transcript (host-side).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

__constant__ float vck[64 * 64];

template <int KR, int KC, int TR, int TC>
__global__ void conv2d_tile(const float* __restrict__ input,
                            float* __restrict__ output,
                            int ir, int ic, int OR, int OC) {
    int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * TC;
    int r0 = (blockIdx.y * blockDim.y + threadIdx.y) * TR;
    if (r0 >= OR || c0 >= OC) return;
    float a[TR][TC] = {};
    #pragma unroll
    for (int i = 0; i < KR; i++) {
        const float* row[TR];
        #pragma unroll
        for (int q = 0; q < TR; q++)
            row[q] = input + (size_t)(r0 + q + i) * ic + c0;
        const float* kp = vck + i * KC;
        #pragma unroll
        for (int j = 0; j < KC; j++) {
            float k0 = kp[j];
            #pragma unroll
            for (int q = 0; q < TR; q++) {
                #pragma unroll
                for (int w = 0; w < TC; w++)
                    a[q][w] += row[q][j + w] * k0;
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < TR; q++)
        #pragma unroll
        for (int w = 0; w < TC; w++)
            if (r0 + q < OR && c0 + w < OC)
                output[(size_t)(r0 + q) * OC + c0 + w] = a[q][w];
}

static bool gate(const float* d_out, const std::vector<float>& in,
                 const std::vector<float>& k, int ir, int ic, int kr, int kc,
                 const char* name) {
    int OR = ir - kr + 1, OC = ic - kc + 1;
    std::vector<float> got((size_t)OR * OC);
    cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost);
    double worst = 0; bool ok = true; int shown = 0;
    for (int r = 0; r < OR; r++)
        for (int c = 0; c < OC; c++) {
            double acc = 0;
            for (int i = 0; i < kr; i++)
                for (int j = 0; j < kc; j++)
                    acc += (double)in[(size_t)(r + i) * ic + (c + j)] * (double)k[i * kc + j];
            double d = fabs(got[(size_t)r * OC + c] - acc) / (1e-4 + 1e-4 * fabs(acc));
            if (d > worst) worst = d;
            if (d > 1) { ok = false; if (shown < 2) { printf("    bad (%d,%d) got=%.5f ref=%.5f\n", r, c, got[(size_t)r * OC + c], acc); shown++; } }
        }
    printf("  %s: worst err/tol %.4f %s\n", name, worst, ok ? "OK" : "FAIL");
    return ok;
}

int main() {
    int ir = 3072, ic = 3072, kr = 15, kc = 15;
    int OR = ir - kr + 1, OC = ic - kc + 1;
    std::mt19937 rng(2);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> in((size_t)ir * ic), k(kr * kc);
    for (auto& v : in) v = ud(rng);
    for (auto& v : k) v = ud(rng);
    float *d_in, *d_k, *d_out;
    cudaMalloc(&d_in, in.size() * 4); cudaMalloc(&d_k, k.size() * 4);
    cudaMalloc(&d_out, (size_t)OR * OC * 4);
    cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k.data(), k.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(vck, k.data(), k.size() * 4);

    dim3 blk(32, 4);
    // v0: 4x4
    {
        dim3 grid((OC + 3) / 4 / 32 * 32 + 32, 0), g;
        g.x = ((OC + 3) / 4 + 31) / 32; g.y = ((OR + 3) / 4 + 3) / 4;
        conv2d_tile<15, 15, 4, 4><<<g, blk>>>(d_in, d_out, ir, ic, OR, OC);
        if (gate(d_out, in, k, ir, ic, kr, kc, "v0 4x4 tile")) {
            float best = 1e9f;
            for (int run = 0; run < 3; run++)
                for (int r = 0; r < 5; r++) {
                    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                    cudaEventRecord(t0);
                    conv2d_tile<15, 15, 4, 4><<<g, blk>>>(d_in, d_out, ir, ic, OR, OC);
                    cudaEventRecord(t1); cudaEventSynchronize(t1);
                    float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms < best) best = ms;
                }
            printf("  v0 4x4 tile    %8.4f ms (%8.1f GFLOPS)\n", best, 2.0 * OR * OC * kr * kc / 1e9 / (best / 1e3));
        }
    }
    // v1: 4x8
    {
        dim3 g(((OC + 7) / 8 + 31) / 32, ((OR + 3) / 4 + 3) / 4);
        conv2d_tile<15, 15, 4, 8><<<g, blk>>>(d_in, d_out, ir, ic, OR, OC);
        if (gate(d_out, in, k, ir, ic, kr, kc, "v1 4x8 tile")) {
            float best = 1e9f;
            for (int run = 0; run < 3; run++)
                for (int r = 0; r < 5; r++) {
                    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                    cudaEventRecord(t0);
                    conv2d_tile<15, 15, 4, 8><<<g, blk>>>(d_in, d_out, ir, ic, OR, OC);
                    cudaEventRecord(t1); cudaEventSynchronize(t1);
                    float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms < best) best = ms;
                }
            printf("  v1 4x8 tile    %8.4f ms (%8.1f GFLOPS)\n", best, 2.0 * OR * OC * kr * kc / 1e9 / (best / 1e3));
        }
    }
    // v2: 8x4
    {
        dim3 g(((OC + 3) / 4 + 31) / 32, ((OR + 7) / 8 + 3) / 4);
        conv2d_tile<15, 15, 8, 4><<<g, blk>>>(d_in, d_out, ir, ic, OR, OC);
        if (gate(d_out, in, k, ir, ic, kr, kc, "v2 8x4 tile")) {
            float best = 1e9f;
            for (int run = 0; run < 3; run++)
                for (int r = 0; r < 5; r++) {
                    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                    cudaEventRecord(t0);
                    conv2d_tile<15, 15, 8, 4><<<g, blk>>>(d_in, d_out, ir, ic, OR, OC);
                    cudaEventRecord(t1); cudaEventSynchronize(t1);
                    float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms < best) best = ms;
                }
            printf("  v2 8x4 tile    %8.4f ms (%8.1f GFLOPS)\n", best, 2.0 * OR * OC * kr * kc / 1e9 / (best / 1e3));
        }
    }
    cudaFree(d_in); cudaFree(d_k); cudaFree(d_out);
    return 0;
}
