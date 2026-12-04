// Variant bench for rms-normalization (measurement harness, not shipped).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>

__global__ void sumsq_float4_kernel(const float4* X, float* out, int N4) {
    float acc = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N4; i += stride) {
        float4 x = X[i];
        acc += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, acc);
}
__global__ void sumsq_tail_kernel(const float* X, float* out, int start, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + start;
    if (i < N) {
        float v = X[i];
        atomicAdd(out, v * v);
    }
}
__global__ void rms_apply_kernel(const float* X, float* O, float inv_rms, float gamma, float beta,
                                 int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < N; i += stride) O[i] = gamma * X[i] * inv_rms + beta;
}
// device-side inv_rms: apply computes 1/sqrt(sumsq/N + eps) itself
__global__ void rms_apply_dev_kernel(const float* X, float* O, const float* sumsq, float gamma,
                                     float beta, int N, float eps) {
    float inv_rms = rsqrtf(*sumsq / N + eps);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < N; i += stride) O[i] = gamma * X[i] * inv_rms + beta;
}

struct Ctx { const float* x; float* out; float* sumsq; int N; };
static Ctx g_ctx;

static void v0_fn(void*) {
    Ctx* c = &g_ctx;
    float* sumsq;
    cudaMalloc(&sumsq, 4);
    float zero = 0.0f;
    cudaMemcpy(sumsq, &zero, 4, cudaMemcpyHostToDevice);
    int N4 = c->N / 4;
    int threads = 256;
    int blocks = (N4 + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    if (N4 > 0) sumsq_float4_kernel<<<blocks, threads>>>((const float4*)c->x, sumsq, N4);
    if (c->N % 4) {
        int tail = c->N - N4 * 4;
        sumsq_tail_kernel<<<(tail + threads - 1) / threads, threads>>>(c->x, sumsq, N4 * 4, c->N);
    }
    cudaDeviceSynchronize();
    float s;
    cudaMemcpy(&s, sumsq, 4, cudaMemcpyDeviceToHost);
    float inv_rms = 1.0f / sqrtf(s / c->N + 1e-5f);
    blocks = (c->N + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    rms_apply_kernel<<<blocks, threads>>>(c->x, c->out, inv_rms, 1.5f, -0.25f, c->N);
    cudaDeviceSynchronize();
    cudaFree(sumsq);
}
static void v1_fn(void*) {
    Ctx* c = &g_ctx;
    cudaMemsetAsync(c->sumsq, 0, 4);
    int N4 = c->N / 4;
    int threads = 256;
    int blocks = (N4 + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    sumsq_float4_kernel<<<blocks, threads>>>((const float4*)c->x, c->sumsq, N4);
    if (c->N % 4) {
        int tail = c->N - N4 * 4;
        sumsq_tail_kernel<<<(tail + threads - 1) / threads, threads>>>(c->x, c->sumsq, N4 * 4, c->N);
    }
    blocks = (c->N + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    rms_apply_dev_kernel<<<blocks, threads>>>(c->x, c->out, c->sumsq, 1.5f, -0.25f, c->N, 1e-5f);
}
int main() {
    int Ns[2] = {100000, 1 << 24};
    std::mt19937 rng(50);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> in(1 << 24);
    for (auto& v : in) v = nd(rng);
    float *d_in, *d_out, *sumsq;
    cudaMalloc(&d_in, in.size() * 4); cudaMalloc(&d_out, in.size() * 4);
    cudaMalloc(&sumsq, 4);
    cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    g_ctx = {d_in, d_out, sumsq, 0};
    for (int s = 0; s < 2; s++) {
        int N = Ns[s];
        printf("N=%d:\n", N);
        g_ctx.N = N;
        for (int v = 0; v < 2; v++) {
            float best = 1e9f;
            for (int run = 0; run < 3; run++)
                for (int r = 0; r < 5; r++) {
                    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                    cudaEventRecord(t0);
                    if (v == 0) v0_fn(0); else v1_fn(0);
                    cudaEventRecord(t1); cudaEventSynchronize(t1);
                    cudaError_t e = cudaGetLastError();
                    if (e != cudaSuccess) { printf("  v%d FAIL: %s\n", v, cudaGetErrorString(e)); cudaGetLastError(); best = -1; break; }
                    float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
                }
            double bytes = 12.0 * N;
            if (best >= 0)
                printf("  v%d %-36s %8.4f ms  (%7.1f GB/s eff)\n", v,
                       v == 0 ? "shipped (malloc + D2H round trip)" : "cached ws + device inv_rms",
                       best, bytes / 1e9 / (best / 1e3));
        }
        // correctness: compare v1 against a CPU reference
        {
            std::vector<float> got(N);
            cudaMemcpy(got.data(), d_out, N * 4, cudaMemcpyDeviceToHost);
            double s = 0;
            for (int i = 0; i < N; i++) s += (double)in[i] * in[i];
            double inv_rms = 1.0 / sqrt(s / N + 1e-5);
            double worst = 0;
            for (int i = 0; i < N; i++) {
                double ref = 1.5 * in[i] * inv_rms - 0.25;
                double d = fabs(got[i] - ref) / (1e-4 + 1e-4 * fabs(ref));
                if (d > worst) worst = d;
            }
            printf("  v1 err/tol vs fp64 ref: %.4f %s\n", worst, worst <= 1 ? "OK" : "FAIL");
        }
    }
    cudaFree(d_in); cudaFree(d_out); cudaFree(sumsq);
    return 0;
}
