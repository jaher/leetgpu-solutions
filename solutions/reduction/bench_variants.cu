// Variant bench for reduction (measurement harness, not shipped).
//   v0: shipped (256 thr, 2 elt/thread, smem tree, atomicAdd per block)
//   v1: warp-shuffle + 8 elt/thread grid-stride (fewer blocks, atomic light)
//   v2: two-kernel (block partials to buffer + finalize kernel)
//   v3: float4 bulk load (4 floats/lane) + shuffle tree, 8 elt/thread
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>

__global__ void v0_kernel(const float* input, float* output, int N) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * (blockDim.x * 2) + tid;
    float sum = 0.0f;
    if (i < N) sum = input[i];
    if (i + blockDim.x < N) sum += input[i + blockDim.x];
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(output, sdata[0]);
}

__inline__ __device__ float warp_reduce(float v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// v1: 256 thr, 8 elt/thread grid-stride; warp shuffle + smem cross-warp (8 vals);
// one atomicAdd per block.
__global__ void __launch_bounds__(256)
v1_kernel(const float* __restrict__ input, float* output, int N) {
    int tid = threadIdx.x;
    float sum = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int idx = blockIdx.x * blockDim.x * 8 + k * blockDim.x + tid;
        if (idx < N) sum += input[idx];
    }
    // warp reduce
    sum = warp_reduce(sum);
    __shared__ float sw[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sw[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sw[lane] : 0.f;
        v = warp_reduce(v);
        if (lane == 0) atomicAdd(output, v);
    }
}

// v2: two-kernel — same body as v1 but writes block partials; tiny finalize.
__global__ void __launch_bounds__(256)
v2_partial_kernel(const float* __restrict__ input, float* __restrict__ partials, int N) {
    int tid = threadIdx.x;
    float sum = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int idx = blockIdx.x * blockDim.x * 8 + k * blockDim.x + tid;
        if (idx < N) sum += input[idx];
    }
    sum = warp_reduce(sum);
    __shared__ float sw[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sw[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sw[lane] : 0.f;
        v = warp_reduce(v);
        if (lane == 0) partials[blockIdx.x] = v;
    }
}
__global__ void v2_final_kernel(const float* partials, float* output, int nblocks) {
    float sum = 0.f;
    for (int i = threadIdx.x; i < nblocks; i += blockDim.x) sum += partials[i];
    sum = warp_reduce(sum);
    __shared__ float sw[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sw[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < blockDim.x / 32) ? sw[lane] : 0.f;
        v = warp_reduce(v);
        if (lane == 0) *output = v;   // overwrite: single block owns the final
    }
}

// v3: float4 bulk (4 floats per lane per step, 2 steps = 8 elt/thread) + shuffle
__global__ void __launch_bounds__(256)
v3_kernel(const float4* __restrict__ input4, float* output, int N4) {
    int tid = threadIdx.x;
    float sum = 0.f;
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        int idx = blockIdx.x * blockDim.x * 2 + k * blockDim.x + tid;
        if (idx < N4) {
            float4 v = input4[idx];
            sum += v.x + v.y + v.z + v.w;
        }
    }
    sum = warp_reduce(sum);
    __shared__ float sw[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sw[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sw[lane] : 0.f;
        v = warp_reduce(v);
        if (lane == 0) atomicAdd(output, v);
    }
}

typedef void (*solve_fn2)(const float*, float*, int);
static void v0_run(const float* in, float* out, int N) {
    int threads = 256;
    int blocks = (N + threads * 2 - 1) / (threads * 2);
    if (blocks < 1) blocks = 1;
    v0_kernel<<<blocks, threads, threads * sizeof(float)>>>(in, out, N);
}
static void v1_run(const float* in, float* out, int N) {
    int threads = 256;
    int blocks = (N + threads * 8 - 1) / (threads * 8);
    v1_kernel<<<blocks, threads>>>(in, out, N);
}
static void v3_run(const float* in, float* out, int N) {
    // N % 4 assumed for the float4 path (bench Ns are multiples of 4)
    v3_kernel<<<(N / 4 + 511) / 512, 256>>>(reinterpret_cast<const float4*>(in), out, N / 4);
}
static void bench(const char* name, solve_fn2 fn, const float* d_in, float* d_out,
                  float* d_part, int N) {
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaMemset(d_out, 0, 4);
            cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
            cudaEventRecord(t0);
            fn(d_in, d_out, N);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("  %-38s FAIL: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); return; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    double gb = 4.0 * N / 1e9;
    printf("  %-38s %8.4f ms  (%7.1f GB/s)\n", name, best, gb / (best / 1e3));
}
static void v2_run(const float* d_in, float* d_out, float* d_part, int N) {
    int threads = 256;
    int blocks = (N + threads * 8 - 1) / (threads * 8);
    v2_partial_kernel<<<blocks, threads>>>(d_in, d_part, N);
    v2_final_kernel<<<1, 256>>>(d_part, d_out, blocks);
}
int main() {
    int Ns[2] = {4194304, 1 << 24};
    std::mt19937 rng(4);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> in(1 << 24);
    for (auto& v : in) v = nd(rng);
    float *d_in, *d_out, *d_part;
    cudaMalloc(&d_in, in.size() * 4); cudaMalloc(&d_out, 4);
    cudaMalloc(&d_part, (1 << 24 / 2048 + 2) * 4);
    for (int s = 0; s < 2; s++) {
        int N = Ns[s];
        printf("N=%d:\n", N);
        bench("v0 shipped (512 elt/block, atomic)", v0_run, d_in, d_out, d_part, N);
        bench("v1 shuffle 8elt/thread atomic", v1_run, d_in, d_out, d_part, N);
        {
            float best = 1e9f;
            for (int run = 0; run < 3; run++)
                for (int r = 0; r < 5; r++) {
                    cudaMemset(d_out, 0, 4);
                    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                    cudaEventRecord(t0);
                    v3_run(d_in, d_out, N);
                    cudaEventRecord(t1); cudaEventSynchronize(t1);
                    cudaError_t e = cudaGetLastError();
                    if (e != cudaSuccess) { printf("  v3 FAIL: %s\n", cudaGetErrorString(e)); cudaGetLastError(); break; }
                    float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
                }
            double gb = 4.0 * N / 1e9;
            printf("  %-38s %8.4f ms  (%7.1f GB/s)\n", "v3 float4 8elt/thread atomic", best, gb / (best / 1e3));
        }
        // v2 timed separately (two launches)
        {
            float best = 1e9f;
            int threads = 256;
            int blocks = (N + threads * 8 - 1) / (threads * 8);
            for (int run = 0; run < 3; run++)
                for (int r = 0; r < 5; r++) {
                    cudaMemset(d_out, 0, 4);
                    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                    cudaEventRecord(t0);
                    v2_partial_kernel<<<blocks, threads>>>(d_in, d_part, N);
                    v2_final_kernel<<<1, 256>>>(d_part, d_out, blocks);
                    cudaEventRecord(t1); cudaEventSynchronize(t1);
                    cudaError_t e = cudaGetLastError();
                    if (e != cudaSuccess) { printf("  v2 FAIL: %s\n", cudaGetErrorString(e)); cudaGetLastError(); break; }
                    float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
                }
            double gb = 4.0 * N / 1e9;
            printf("  %-38s %8.4f ms  (%7.1f GB/s)\n", "v2 two-kernel partials+finalize", best, gb / (best / 1e3));
        }
    }
    // correctness spot-check at N=4M
    {
        int N = 4194304;
        double ref = 0; for (int i = 0; i < N; i++) ref += in[i];
        float *d_in, *d_out, *d_part;
        cudaMalloc(&d_in, N * 4); cudaMalloc(&d_out, 4); cudaMalloc(&d_part, 8192 * 4);
        cudaMemcpy(d_in, in.data(), N * 4, cudaMemcpyHostToDevice);
        float got[4];
        solve_fn2 fns[2] = {v0_run, v1_run};
        const char* names[2] = {"v0", "v1"};
        for (int k = 0; k < 2; k++) {
            cudaMemset(d_out, 0, 4);
            fns[k](d_in, d_out, N);
            cudaMemcpy(got, d_out, 4, cudaMemcpyDeviceToHost);
            printf("  %s got %.3f vs cpu %.3f (diff %.2e)\n", names[k], got[0], ref, fabs(got[0] - ref));
        }
        cudaMemset(d_out, 0, 4);
        v3_run(d_in, d_out, N);
        cudaMemcpy(got, d_out, 4, cudaMemcpyDeviceToHost);
        printf("  v3 got %.3f vs cpu %.3f (diff %.2e)\n", got[0], ref, fabs(got[0] - ref));
        cudaMemset(d_out, 0, 4);
        v2_run(d_in, d_out, d_part, N);
        cudaMemcpy(got, d_out, 4, cudaMemcpyDeviceToHost);
        printf("  v2 got %.3f vs cpu %.3f (diff %.2e)\n", got[0], ref, fabs(got[0] - ref));
        cudaFree(d_in); cudaFree(d_out); cudaFree(d_part);
    }
    return 0;
}
