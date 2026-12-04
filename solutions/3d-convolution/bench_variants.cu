// Variant bench for 3d-convolution (measurement harness, not shipped).
//   v0: shipped 1x4 x-tile (templated 5x5x5)
//   v1: 1x4x2 (x-tile + 2 z-outputs per thread)
//   v2: 2x1x4 (2 x-tiles x 4-wide — 8 outputs)
//   v3: v0 with a 2x2x2 thread-block-dim sweep (256 threads as (16,4,4) vs
//       shipped (32,4,2)-class — measured via launch config variants)
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

__constant__ float vck[16 * 16 * 16];

template <int KD, int KR, int KC, int TX>
__global__ void conv3d_t(const float* __restrict__ input,
                         float* __restrict__ output,
                         int id, int ir, int ic, int OD, int OR, int OC) {
    int x0 = (blockIdx.x * blockDim.x + threadIdx.x) * TX;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x0 >= OC || y >= OR || z >= OD) return;
    float a[TX] = {};
    #pragma unroll
    for (int dz = 0; dz < KD; dz++) {
        const float* in_z = input + (size_t)(z + dz) * ir * ic + (size_t)y * ic + x0;
        const float* k_z = vck + dz * KR * KC;
        #pragma unroll
        for (int dy = 0; dy < KR; dy++) {
            const float* in_row = in_z + (size_t)dy * ic;
            const float* k_row = k_z + dy * KC;
            #pragma unroll
            for (int dx = 0; dx < KC; dx++) {
                float k0 = k_row[dx];
                #pragma unroll
                for (int w = 0; w < TX; w++) a[w] += in_row[dx + w] * k0;
            }
        }
    }
    size_t base = ((size_t)z * OR + y) * OC + x0;
    #pragma unroll
    for (int w = 0; w < TX; w++)
        if (x0 + w < OC) output[base + w] = a[w];
}

// v1: z-pair tile
template <int KD, int KR, int KC>
__global__ void conv3d_z2(const float* __restrict__ input,
                          float* __restrict__ output,
                          int id, int ir, int ic, int OD, int OR, int OC) {
    int x0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = (blockIdx.z * blockDim.z + threadIdx.z) * 2;
    if (x0 >= OC || y >= OR || z >= OD) return;
    float a[2][4] = {};
    #pragma unroll
    for (int dz = 0; dz < KD; dz++) {
        #pragma unroll
        for (int zz = 0; zz < 2 && z + zz + dz < id; zz++) {
            const float* in_z = input + (size_t)(z + zz + dz) * ir * ic + (size_t)y * ic + x0;
            const float* k_z = vck + dz * KR * KC;
            #pragma unroll
            for (int dy = 0; dy < KR; dy++) {
                const float* in_row = in_z + (size_t)dy * ic;
                const float* k_row = k_z + dy * KC;
                #pragma unroll
                for (int dx = 0; dx < KC; dx++) {
                    float k0 = k_row[dx];
                    #pragma unroll
                    for (int w = 0; w < 4; w++) a[zz][w] += in_row[dx + w] * k0;
                }
            }
        }
    }
    #pragma unroll
    for (int zz = 0; zz < 2; zz++) {
        if (z + zz < OD) {
            size_t base = ((size_t)(z + zz) * OR + y) * OC + x0;
            #pragma unroll
            for (int w = 0; w < 4; w++)
                if (x0 + w < OC) output[base + w] = a[zz][w];
        }
    }
}

static bool gate(const float* d_out, const std::vector<float>& in,
                 const std::vector<float>& k, int id, int ir, int ic,
                 int kd, int kr, int kc, const char* name) {
    int od = id - kd + 1, orw = ir - kr + 1, oc = ic - kc + 1;
    std::vector<float> got((size_t)od * orw * oc);
    cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost);
    double worst = 0; bool ok = true; int shown = 0;
    for (int z = 0; z < od; z++)
        for (int y = 0; y < orw; y++)
            for (int x = 0; x < oc; x++) {
                double acc = 0;
                for (int dz = 0; dz < kd; dz++)
                    for (int dy = 0; dy < kr; dy++)
                        for (int dx = 0; dx < kc; dx++)
                            acc += (double)in[((size_t)(z + dz) * ir + (y + dy)) * ic + (x + dx)]
                                 * (double)k[(dz * kr + dy) * kc + dx];
                double ref = got[((size_t)z * orw + y) * oc + x];
                double d = fabs(ref - acc) / (1e-4 + 1e-4 * fabs(acc));
                if (d > worst) worst = d;
                if (d > 1) { ok = false; if (shown < 2) { printf("    bad (%d,%d,%d) got=%.5f ref=%.5f\n", z, y, x, ref, acc); shown++; } }
            }
    printf("  %s: worst err/tol %.4f %s\n", name, worst, ok ? "OK" : "FAIL");
    return ok;
}

int main() {
    int id = 256, ir = 128, ic = 128, kd = 5, kr = 5, kc = 5;
    int od = id - kd + 1, orw = ir - kr + 1, oc = ic - kc + 1;
    std::mt19937 rng(4);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> in((size_t)id * ir * ic), k((size_t)kd * kr * kc);
    for (auto& v : in) v = ud(rng);
    for (auto& v : k) v = ud(rng);
    float *d_in, *d_k, *d_out;
    cudaMalloc(&d_in, in.size() * 4); cudaMalloc(&d_k, k.size() * 4);
    cudaMalloc(&d_out, (size_t)od * orw * oc * 4);
    cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k.data(), k.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(vck, k.data(), k.size() * 4);

    double gf = 2.0 * od * orw * oc * kd * kr * kc / 1e9;
    // v0 shipped: 1x4, block (32,4,2)
    {
        dim3 blk(32, 4, 2);
        dim3 g((oc / 4 + 31) / 32, (orw + 3) / 4, (od + 1) / 2);
        conv3d_t<5, 5, 5, 4><<<g, blk>>>(d_in, d_out, id, ir, ic, od, orw, oc);
        if (gate(d_out, in, k, id, ir, ic, kd, kr, kc, "v0 1x4 (shipped)")) {
            float best = 1e9f;
            for (int run = 0; run < 3; run++)
                for (int r = 0; r < 5; r++) {
                    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                    cudaEventRecord(t0);
                    conv3d_t<5, 5, 5, 4><<<g, blk>>>(d_in, d_out, id, ir, ic, od, orw, oc);
                    cudaEventRecord(t1); cudaEventSynchronize(t1);
                    float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms < best) best = ms;
                }
            printf("  v0 1x4 (32,4,2)   %8.4f ms (%8.1f GFLOPS)\n", best, gf / (best / 1e3));
        }
    }
    // v3a: block (16,8,2)
    {
        dim3 blk(16, 8, 2);
        dim3 g((oc / 4 + 15) / 16, (orw + 7) / 8, (od + 1) / 2);
        conv3d_t<5, 5, 5, 4><<<g, blk>>>(d_in, d_out, id, ir, ic, od, orw, oc);
        if (gate(d_out, in, k, id, ir, ic, kd, kr, kc, "v3a 1x4 (16,8,2)")) {
            float best = 1e9f;
            for (int run = 0; run < 3; run++)
                for (int r = 0; r < 5; r++) {
                    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                    cudaEventRecord(t0);
                    conv3d_t<5, 5, 5, 4><<<g, blk>>>(d_in, d_out, id, ir, ic, od, orw, oc);
                    cudaEventRecord(t1); cudaEventSynchronize(t1);
                    float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms < best) best = ms;
                }
            printf("  v3a 1x4 (16,8,2)  %8.4f ms (%8.1f GFLOPS)\n", best, gf / (best / 1e3));
        }
    }
    // v1: z2 tile
    {
        dim3 blk(32, 4, 1);
        dim3 g((oc / 4 + 31) / 32, (orw + 3) / 4, (od + 1) / 2);
        conv3d_z2<5, 5, 5><<<g, blk>>>(d_in, d_out, id, ir, ic, od, orw, oc);
        if (gate(d_out, in, k, id, ir, ic, kd, kr, kc, "v1 1x4x2 z-tile")) {
            float best = 1e9f;
            for (int run = 0; run < 3; run++)
                for (int r = 0; r < 5; r++) {
                    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                    cudaEventRecord(t0);
                    conv3d_z2<5, 5, 5><<<g, blk>>>(d_in, d_out, id, ir, ic, od, orw, oc);
                    cudaEventRecord(t1); cudaEventSynchronize(t1);
                    float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms < best) best = ms;
                }
            printf("  v1 1x4x2 z-tile   %8.4f ms (%8.1f GFLOPS)\n", best, gf / (best / 1e3));
        }
    }
    // v2: 8-wide x tile
    {
        dim3 blk(16, 4, 2);
        dim3 g((oc / 8 + 15) / 16, (orw + 3) / 4, (od + 1) / 2);
        conv3d_t<5, 5, 5, 8><<<g, blk>>>(d_in, d_out, id, ir, ic, od, orw, oc);
        if (gate(d_out, in, k, id, ir, ic, kd, kr, kc, "v2 1x8 x-tile")) {
            float best = 1e9f;
            for (int run = 0; run < 3; run++)
                for (int r = 0; r < 5; r++) {
                    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                    cudaEventRecord(t0);
                    conv3d_t<5, 5, 5, 8><<<g, blk>>>(d_in, d_out, id, ir, ic, od, orw, oc);
                    cudaEventRecord(t1); cudaEventSynchronize(t1);
                    float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms < best) best = ms;
                }
            printf("  v2 1x8 x-tile     %8.4f ms (%8.1f GFLOPS)\n", best, gf / (best / 1e3));
        }
    }
    cudaFree(d_in); cudaFree(d_k); cudaFree(d_out);
    return 0;
}
