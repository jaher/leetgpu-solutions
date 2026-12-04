// Round-4 variants for simple-inference (measurement harness).
//   v0: shipped thread-per-output (16x16 blocks)
//   v1: warp-per-row (lanes cover out_features, k-loop reads input row
//       broadcast + weight rows coalesced)
//   v2: regblock 32x32 tile 4x4/thread (batched-matmul 64x64 pattern, K=512)
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

__global__ void v0_kernel(const float* input, const float* weight, const float* bias,
                          float* output, int batch, int in_features, int out_features) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < batch && col < out_features) {
        float acc = bias ? bias[col] : 0.0f;
        const float* w = weight + (size_t)col * in_features;
        const float* x = input + (size_t)row * in_features;
        for (int k = 0; k < in_features; k++) acc += x[k] * w[k];
        output[(size_t)row * out_features + col] = acc;
    }
}
// v1: warp per (row, j-chunk of 32)
__global__ void v1_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                          const float* __restrict__ bias, float* __restrict__ output,
                          int batch, int in_features, int out_features) {
    int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    long long total = (long long)batch * (out_features / 32 + ((out_features % 32) ? 1 : 0));
    long long stride = (long long)gridDim.x * (blockDim.x / 32);
    for (long long idx = warp; idx < total; idx += stride) {
        int row = (int)(idx * 32 / out_features);
        int j0 = (int)(idx * 32 % out_features);
        int j = j0 + lane;
        if (row >= batch) continue;
        const float* x = input + (size_t)row * in_features;
        const float* w = weight + (size_t)j * in_features;
        float acc = (bias && j < out_features) ? bias[j] : 0.0f;
        if (j < out_features) {
            for (int k = 0; k < in_features; k++) acc += x[k] * w[k];
            output[(size_t)row * out_features + j] = acc;
        }
    }
}
// v2: 32x32 output tile, 4x4 per thread, K-loop with float4 input reuse
__global__ void __launch_bounds__(64)
v2_kernel(const float* __restrict__ input, const float* __restrict__ weight,
          const float* __restrict__ bias, float* __restrict__ output,
          int batch, int in_features, int out_features) {
    __shared__ float xs[32][32 + 1];   // input tile: 32 rows x 32 K-vals
    __shared__ float ws[32][32 + 4];   // weight tile: 32 cols x 32 K-vals
    int row0 = blockIdx.y * 32, col0 = blockIdx.x * 32;
    int tx = threadIdx.x, ty = threadIdx.y;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < in_features; k0 += 32) {
        // stage input[row0+r][k0+c] and weight[col0+c][k0+r]
        for (int idx = tx + ty * 8; idx < 32 * 32; idx += 64) {
            int r = idx / 32, c = idx % 32;
            int gr = row0 + r, gc = k0 + c;
            xs[r][c] = (gr < batch && gc < in_features) ? input[(size_t)gr * in_features + gc] : 0.0f;
            int wrow = col0 + c, wcol = k0 + r;
            ws[c][r] = (wrow < out_features && wcol < in_features)
                     ? weight[(size_t)wrow * in_features + wcol] : 0.0f;
        }
        __syncthreads();
        for (int kk = 0; kk < 32; kk++) {
            float xr[4], wr[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) xr[i] = xs[ty * 4 + i][kk];
            #pragma unroll
            for (int j = 0; j < 4; j++) wr[j] = ws[tx * 4 + j][kk];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += xr[i] * wr[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int r = row0 + ty * 4 + i, c = col0 + tx * 4 + j;
            if (r < batch && c < out_features) {
                float v = acc[i][j] + (bias ? bias[c] : 0.0f);
                output[(size_t)r * out_features + c] = v;
            }
        }
}
int main() {
    int batch = 1000, inf = 512, outf = 256;
    std::mt19937 rng(41);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> I((size_t)batch * inf), W((size_t)outf * inf), B(outf), O((size_t)batch * outf);
    for (auto& v : I) v = nd(rng);
    for (auto& v : W) v = nd(rng);
    for (auto& v : B) v = nd(rng);
    float *d_i, *d_w, *d_b, *d_o;
    cudaMalloc(&d_i, I.size() * 4); cudaMalloc(&d_w, W.size() * 4);
    cudaMalloc(&d_b, B.size() * 4); cudaMalloc(&d_o, O.size() * 4);
    cudaMemcpy(d_i, I.data(), I.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, W.data(), W.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, B.data(), B.size() * 4, cudaMemcpyHostToDevice);
    double gf = 2.0 * batch * inf * outf / 1e9;
    auto gate_time = [&](const char* name, auto&& fn) {
        fn();
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  %-28s FAIL: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); return; }
        std::vector<float> got((size_t)batch * outf);
        cudaMemcpy(got.data(), d_o, got.size() * 4, cudaMemcpyDeviceToHost);
        double worst = 0; bool ok = true;
        for (int r = 0; r < batch; r += 13)
            for (int c = 0; c < outf; c += 7) {
                double acc = B[c];
                for (int k = 0; k < inf; k++) acc += (double)I[(size_t)r * inf + k] * W[(size_t)c * inf + k];
                double d = fabs(got[(size_t)r * outf + c] - acc) / (1e-4 + 1e-4 * fabs(acc));
                if (d > worst) worst = d;
                if (d > 1) ok = false;
            }
        if (!ok) { printf("  %-28s WRONG (worst %.2f)\n", name, worst); return; }
        float best = 1e9f;
        for (int run = 0; run < 3; run++)
            for (int r2 = 0; r2 < 5; r2++) {
                cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                cudaEventRecord(t0);
                fn();
                cudaEventRecord(t1); cudaEventSynchronize(t1);
                float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
            }
        printf("  %-28s %8.4f ms  (%7.1f GFLOPS)\n", name, best, gf / (best / 1e3));
    };
    gate_time("v0 shipped (thread-per-out)", [&] {
        v0_kernel<<<dim3((outf + 15) / 16, (batch + 15) / 16), dim3(16, 16)>>>(d_i, d_w, d_b, d_o, batch, inf, outf);
    });
    gate_time("v1 warp-per-(row,jchunk)", [&] {
        v1_kernel<<<(batch * (outf / 32) + 7) / 8, 8 * 32>>>(d_i, d_w, d_b, d_o, batch, inf, outf);
    });
    gate_time("v2 regblock 32x32 4x4", [&] {
        v2_kernel<<<dim3((outf + 31) / 32, (batch + 31) / 32), dim3(8, 8)>>>(d_i, d_w, d_b, d_o, batch, inf, outf);
    });
    cudaFree(d_i); cudaFree(d_w); cudaFree(d_b); cudaFree(d_o);
    return 0;
}
