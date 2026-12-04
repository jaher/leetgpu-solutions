// Round-3 variants for rgb-to-grayscale (measurement harness, not shipped).
//   v0: shipped scalar (3 loads/px, 1 store)
//   v1: float4 4-pixel path (3 float4 loads per 4 pixels — the 2026-11-29
//       paper rejection, now measured at the platform perf shapes)
//   v2: 2-px/thread scalar ILP
//   v3: v0 + __ldg
//   v4: threads=512
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

__global__ void v0_kernel(const float* __restrict__ input, float* __restrict__ output, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        int base = i * 3;
        output[i] = 0.299f * input[base + 0] + 0.587f * input[base + 1] +
                    0.114f * input[base + 2];
    }
}
__global__ void v1_kernel(const float4* __restrict__ in4, float4* __restrict__ out4, int npix4) {
    // each float4 = 4/3 pixels? No — 3 floats per pixel: 4 pixels = 12
    // floats = 3 float4 loads. Thread t handles pixels [4t, 4t+4):
    // floats [12t, 12t+12) = float4s [3t, 3t+3).
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < npix4) {
        float4 a = in4[3 * t + 0];
        float4 b = in4[3 * t + 1];
        float4 c = in4[3 * t + 2];
        float g0 = 0.299f * a.x + 0.587f * a.y + 0.114f * a.z;
        float g1 = 0.299f * a.w + 0.587f * b.x + 0.114f * b.y;
        float g2 = 0.299f * b.z + 0.587f * b.w + 0.114f * c.x;
        float g3 = 0.299f * c.y + 0.587f * c.z + 0.114f * c.w;
        out4[t] = make_float4(g0, g1, g2, g3);
    }
}
__global__ void v2_kernel(const float* __restrict__ input, float* __restrict__ output, int total) {
    int i0 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        int i = i0 + k;
        if (i < total) {
            int base = i * 3;
            output[i] = 0.299f * input[base + 0] + 0.587f * input[base + 1] +
                        0.114f * input[base + 2];
        }
    }
}
__global__ void v3_kernel(const float* __restrict__ input, float* __restrict__ output, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        int base = i * 3;
        output[i] = 0.299f * __ldg(input + base + 0) + 0.587f * __ldg(input + base + 1) +
                    0.114f * __ldg(input + base + 2);
    }
}
int main() {
    int shapes[2][2] = {{2048, 2048}, {4096, 4096}};
    std::mt19937 rng(21);
    std::uniform_real_distribution<float> ud(0.f, 255.f);
    int maxP = 4096 * 4096;
    std::vector<float> in((size_t)maxP * 3), out(maxP);
    for (auto& v : in) v = ud(rng);
    float *d_in, *d_out;
    cudaMalloc(&d_in, (size_t)maxP * 3 * 4); cudaMalloc(&d_out, (size_t)maxP * 4);
    cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    for (int s = 0; s < 2; s++) {
        int w = shapes[s][0], h = shapes[s][1];
        int total = w * h;
        printf("%dx%d (%.2fM px):\n", w, h, total / 1e6);
        double gb = 16.0 * total / 1e9;
        auto run = [&](const char* name, auto&& fn) {
            fn();
            cudaError_t e = cudaDeviceSynchronize();
            if (e != cudaSuccess) { printf("  %-26s FAIL: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); return; }
            // correctness
            std::vector<float> got(total);
            cudaMemcpy(got.data(), d_out, (size_t)total * 4, cudaMemcpyDeviceToHost);
            double worst = 0; bool ok = true;
            for (int i = 0; i < total; i += 997) {
                int base = i * 3;
                double ref = 0.299 * in[base] + 0.587 * in[base + 1] + 0.114 * in[base + 2];
                double d = fabs(got[i] - ref) / (1e-4 + 1e-4 * fabs(ref));
                if (d > worst) worst = d;
                if (d > 1) ok = false;
            }
            if (!ok) { printf("  %-26s WRONG (worst %.2f)\n", name, worst); return; }
            float best = 1e9f;
            for (int run2 = 0; run2 < 3; run2++)
                for (int r = 0; r < 5; r++) {
                    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                    cudaEventRecord(t0);
                    fn();
                    cudaEventRecord(t1); cudaEventSynchronize(t1);
                    float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
                }
            printf("  %-26s %8.4f ms  (%7.1f GB/s) worst %.4f\n", name, best, gb / (best / 1e3), worst);
        };
        int thr = 256;
        run("v0 shipped scalar", [&] {
            v0_kernel<<<(total + thr - 1) / thr, thr>>>(d_in, d_out, total);
        });
        if (total % 4 == 0)
            run("v1 float4 4px/thread", [&] {
                v1_kernel<<<(total / 4 + thr - 1) / thr, thr>>>((const float4*)d_in, (float4*)d_out, total / 4);
            });
        run("v2 2-px/thread ILP", [&] {
            v2_kernel<<<(total / 2 + thr - 1) / thr, thr>>>(d_in, d_out, total);
        });
        run("v3 __ldg", [&] {
            v3_kernel<<<(total + thr - 1) / thr, thr>>>(d_in, d_out, total);
        });
        run("v4 threads=512", [&] {
            v0_kernel<<<(total + 511) / 512, 512>>>(d_in, d_out, total);
        });
    }
    cudaFree(d_in); cudaFree(d_out);
    return 0;
}
