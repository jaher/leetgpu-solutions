// Variant bench for 1d-convolution (measurement harness, not shipped).
//   v0: shipped (global-memory kernel reads, one thread per output)
//   v1: __constant__ kernel array (T106) — broadcast-cached
//   v2: v1 + per-block smem input tile with halo (block covers 256 outputs,
//       loads 256+k-1 inputs once from global, k-loop reads smem)
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

__global__ void v0_kernel(const float* input, const float* kernel, float* output,
                          int input_size, int kernel_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < input_size - kernel_size + 1) {
        float acc = 0.0f;
        for (int j = 0; j < kernel_size; j++) acc += input[i + j] * kernel[j];
        output[i] = acc;
    }
}

__constant__ float c_k[4096];

__global__ void v1_kernel(const float* __restrict__ input, float* output,
                          int input_size, int kernel_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < input_size - kernel_size + 1) {
        float acc = 0.0f;
        for (int j = 0; j < kernel_size; j++) acc += input[i + j] * c_k[j];
        output[i] = acc;
    }
}

#define TB 256
__global__ void __launch_bounds__(256)
v2_kernel(const float* __restrict__ input, float* output,
          int input_size, int kernel_size) {
    // block covers TB outputs starting at i0; needs input[i0 .. i0+TB+k-2]
    extern __shared__ float sm[];
    int i0 = blockIdx.x * TB;
    int osz = input_size - kernel_size + 1;
    int tid = threadIdx.x;
    // cooperative load of TB + k - 1 inputs
    int need = TB + kernel_size - 1;
    for (int t = tid; t < need; t += blockDim.x) {
        int idx = i0 + t;
        sm[t] = (idx < input_size) ? input[idx] : 0.0f;
    }
    __syncthreads();
    int i = i0 + tid;
    if (i < osz) {
        float acc = 0.0f;
        for (int j = 0; j < kernel_size; j++) acc += sm[tid + j] * c_k[j];
        output[i] = acc;
    }
}

static bool gate(const float* d_out, const std::vector<float>& in,
                 const std::vector<float>& k, int isz, int ksz, const char* name) {
    int osz = isz - ksz + 1;
    std::vector<float> got(osz);
    cudaMemcpy(got.data(), d_out, osz * 4, cudaMemcpyDeviceToHost);
    double worst = 0; bool ok = true; int shown = 0;
    for (int i = 0; i < osz; i++) {
        double acc = 0;
        for (int j = 0; j < ksz; j++) acc += (double)in[i + j] * (double)k[j];
        double d = fabs(got[i] - acc) / (1e-4 + 1e-4 * fabs(acc));
        if (d > worst) worst = d;
        if (d > 1 && shown < 2) { printf("    bad i=%d got=%.5f ref=%.5f\n", i, got[i], acc); shown++; }
        if (d > 1) ok = false;
    }
    printf("  %s: worst err/tol %.4f %s\n", name, worst, ok ? "OK" : "FAIL");
    return ok;
}

static float timed1(void (*fn)(const float*, const float*, float*, int, int), const float* d_in, const float* d_k_g, float* d_out, int isz, int ksz) {
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
            cudaEventRecord(t0);
            fn(d_in, d_k_g, d_out, isz, ksz);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("    FAIL: %s\n", cudaGetErrorString(e)); cudaGetLastError(); return -1; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    return best;
}
static void v1_run(const float* in, const float* kin, float* out, int isz, int ksz) {
    v1_kernel<<<(isz - ksz + 1 + 255) / 256, 256>>>(in, out, isz, ksz);
}
static void v2_run(const float* in, const float* kin, float* out, int isz, int ksz) {
    int smem = (TB + ksz - 1) * 4;
    cudaFuncSetAttribute(v2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    v2_kernel<<<(isz - ksz + 1 + TB - 1) / TB, TB, smem>>>(in, out, isz, ksz);
}
int main() {
    int shapes[2][2] = {{1500000, 2047}, {8192, 511}};
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> in(1500000), k(2047);
    for (auto& v : in) v = ud(rng);
    for (auto& v : k) v = ud(rng);
    float *d_in, *d_k, *d_out;
    cudaMalloc(&d_in, in.size() * 4); cudaMalloc(&d_k, k.size() * 4);
    cudaMalloc(&d_out, in.size() * 4);
    cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k.data(), k.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(c_k, k.data(), 2047 * 4);
    for (int s = 0; s < 2; s++) {
        int isz = shapes[s][0], ksz = shapes[s][1];
        int osz = isz - ksz + 1;
        printf("in=%d k=%d:\n", isz, ksz);
        // v0
        v0_kernel<<<(osz + 255) / 256, 256>>>(d_in, d_k, d_out, isz, ksz);
        if (gate(d_out, in, k, isz, ksz, "v0 shipped")) {
            float ms = timed1(v0_kernel, d_in, d_k, d_out, isz, ksz);
            if (ms >= 0) printf("  v0 shipped                    %8.4f ms (%8.1f GFLOPS)\n",
                                ms, 2.0 * osz * ksz / 1e9 / (ms / 1e3));
        }
        // v1
        v1_run(d_in, d_k, d_out, isz, ksz);
        if (gate(d_out, in, k, isz, ksz, "v1 __constant__ kernel")) {
            float ms = timed1(v1_run, d_in, d_k, d_out, isz, ksz);
            if (ms >= 0) printf("  v1 constant kernel            %8.4f ms (%8.1f GFLOPS)\n",
                                ms, 2.0 * osz * ksz / 1e9 / (ms / 1e3));
        }
        // v2
        v2_run(d_in, d_k, d_out, isz, ksz);
        if (gate(d_out, in, k, isz, ksz, "v2 smem tile + constant")) {
            float best = 1e9f;
            for (int run = 0; run < 3; run++)
                for (int r = 0; r < 5; r++) {
                    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                    cudaEventRecord(t0);
                    v2_run(d_in, d_k, d_out, isz, ksz);
                    cudaEventRecord(t1); cudaEventSynchronize(t1);
                    cudaError_t e = cudaGetLastError();
                    if (e != cudaSuccess) { printf("    FAIL: %s\n", cudaGetErrorString(e)); cudaGetLastError(); best = -1; break; }
                    float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
                }
            if (best >= 0) printf("  v2 smem tile + constant       %8.4f ms (%8.1f GFLOPS)\n",
                                 best, 2.0 * osz * ksz / 1e9 / (best / 1e3));
        }
    }
    cudaFree(d_in); cudaFree(d_k); cudaFree(d_out);
    return 0;
}
