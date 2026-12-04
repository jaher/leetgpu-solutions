// Variant bench for prefix-sum (measurement harness, not shipped).
//   v0: shipped (per-call cudaMalloc/Free, 3 launches)
//   v1: cached partials workspace (round-1 softmax pattern)
//   v2: v1 + fused add_offsets into scan (2 launches)
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

#define BLOCK 256

__global__ void scan_kernel(const float* input, float* output, float* partials, int N) {
    __shared__ float temp[2 * BLOCK];
    int base = blockIdx.x * (2 * BLOCK);
    int tid = threadIdx.x;
    float a = (base + 2 * tid < N) ? input[base + 2 * tid] : 0.0f;
    float b = (base + 2 * tid + 1 < N) ? input[base + 2 * tid + 1] : 0.0f;
    temp[2 * tid] = a;
    temp[2 * tid + 1] = b;
    __syncthreads();
    int offset = 1;
    for (int d = 2 * BLOCK >> 1; d > 0; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            int ai = offset * (2 * tid + 1) - 1;
            int bi = offset * (2 * tid + 2) - 1;
            temp[bi] += temp[ai];
        }
        offset *= 2;
    }
    __syncthreads();
    if (tid == 0) {
        partials[blockIdx.x] = temp[2 * BLOCK - 1];
        temp[2 * BLOCK - 1] = 0;
    }
    for (int d = 1; d < 2 * BLOCK; d *= 2) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            int ai = offset * (2 * tid + 1) - 1;
            int bi = offset * (2 * tid + 2) - 1;
            float t = temp[ai];
            temp[ai] = temp[bi];
            temp[bi] += t;
        }
    }
    __syncthreads();
    if (base + 2 * tid < N) output[base + 2 * tid] = temp[2 * tid] + a;
    if (base + 2 * tid + 1 < N) output[base + 2 * tid + 1] = temp[2 * tid + 1] + b;
}

__global__ void scan_small(float* data, int n) {
    __shared__ float temp[512];
    int tid = threadIdx.x;
    float a = (2 * tid < n) ? data[2 * tid] : 0.0f;
    float b = (2 * tid + 1 < n) ? data[2 * tid + 1] : 0.0f;
    temp[2 * tid] = a;
    temp[2 * tid + 1] = b;
    __syncthreads();
    int offset = 1;
    for (int d = 256; d > 0; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            int ai = offset * (2 * tid + 1) - 1;
            int bi = offset * (2 * tid + 2) - 1;
            temp[bi] += temp[ai];
        }
        offset *= 2;
    }
    __syncthreads();
    if (tid == 0) temp[511] = 0;
    for (int d = 1; d < 512; d *= 2) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            int ai = offset * (2 * tid + 1) - 1;
            int bi = offset * (2 * tid + 2) - 1;
            float t = temp[ai];
            temp[ai] = temp[bi];
            temp[bi] += t;
        }
    }
    __syncthreads();
    if (2 * tid < n) data[2 * tid] = temp[2 * tid] + a;
    if (2 * tid + 1 < n) data[2 * tid + 1] = temp[2 * tid + 1] + b;
}

__global__ void add_offsets_kernel(float* output, const float* offsets, int N) {
    int base = blockIdx.x * (2 * BLOCK);
    float off = (blockIdx.x > 0) ? offsets[blockIdx.x - 1] : 0.0f;
    int idx = base + threadIdx.x;
    if (idx < N) output[idx] += off;
    idx += BLOCK;
    if (idx < N) output[idx] += off;
}

// v2 fused: scan writes chunk results pre-offset AND adds the scanned offset
// in the same pass (offsets computed by a tiny pre-kernel over partials).
// Simplest correct fusion: keep 3 kernels but merge scan_small into the
// scan_kernel of chunk 0? Requires grid sync — skip; instead fuse
// add_offsets' read-modify-write into the SCAN's store phase by launching
// scan AFTER scan_small? Order violation.
// Real fusion (v2): scan_kernel also loads the (already-scanned) offset —
// requires partials scanned BEFORE scan runs. Two-phase: phase A kernel
// computes chunk totals only (no output write); scan_small; phase B = the
// original scan writing output + offset — that's 3 launches too but phase A
// reads only (no output write), phase B re-reads input. Not obviously better.
// v2 = single-pass decoupled look-back is the true collapse; keep it simple:
// v2 here = cached workspace + ONE launch structure where scan_kernel writes
// output WITH offset folded, offsets from atomic-ordered flag... T38 is a
// redesign; measure the cheap wins first.
static void v0_run(const float* in, float* out, int N, float** ws, int* ws_cap) {
    int chunks = (N + 2 * BLOCK - 1) / (2 * BLOCK);
    if (chunks <= 1) {
        cudaMemcpyAsync(out, in, N * sizeof(float), cudaMemcpyDeviceToDevice);
        scan_small<<<1, BLOCK>>>(out, N);
        return;
    }
    float* partials;
    cudaMalloc(&partials, chunks * sizeof(float));
    scan_kernel<<<chunks, BLOCK>>>(in, out, partials, N);
    scan_small<<<1, BLOCK>>>(partials, chunks);
    add_offsets_kernel<<<chunks, BLOCK>>>(out, partials, N);
    cudaDeviceSynchronize();
    cudaFree(partials);
}
static void v1_run(const float* in, float* out, int N, float** ws_p, int* ws_cap) {
    float* ws = *ws_p;
    int chunks = (N + 2 * BLOCK - 1) / (2 * BLOCK);
    if (chunks <= 1) {
        cudaMemcpyAsync(out, in, N * sizeof(float), cudaMemcpyDeviceToDevice);
        scan_small<<<1, BLOCK>>>(out, N);
        return;
    }
    if (*ws_cap < chunks) {
        cudaFree(ws);
        cudaMalloc(&ws, chunks * sizeof(float));
        *ws_cap = chunks;
        *ws_p = ws;
    }
    scan_kernel<<<chunks, BLOCK>>>(in, out, ws, N);
    scan_small<<<1, BLOCK>>>(ws, chunks);
    add_offsets_kernel<<<chunks, BLOCK>>>(out, ws, N);
    cudaDeviceSynchronize();
}
// correctness gate + timing
static float timed(void (*fn)(const float*, float*, int, float**, int*),
                   const float* d_in, float* d_out, int N, float** ws, int* wsc) {
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
            cudaEventRecord(t0);
            fn(d_in, d_out, N, ws, wsc);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("  FAIL: %s\n", cudaGetErrorString(e)); cudaGetLastError(); return -1; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    return best;
}
static bool check(const float* d_out, const std::vector<float>& in, int N, const char* name) {
    std::vector<float> got(N);
    cudaMemcpy(got.data(), d_out, N * 4, cudaMemcpyDeviceToHost);
    double acc = 0, worst = 0;
    bool ok = true;
    for (int i = 0; i < N; i++) {
        acc += in[i];
        double ref = acc;
        double d = fabs((double)got[i] - ref) / (0.01 + 0.01 * fabs(ref));
        if (d > worst) worst = d;
        if (d > 1) ok = false;
    }
    printf("  %s: worst err/tol %.4f %s\n", name, worst, ok ? "OK" : "FAIL");
    return ok;
}
int main() {
    int Ns[2] = {250000, 260000};  // 16M exceeds the shipped 512-chunk scan_small cap
    std::mt19937 rng(6);
    std::uniform_real_distribution<float> ud(-100.0f, 100.0f);  // harness data class
    std::vector<float> in(1 << 24);
    for (auto& v : in) v = ud(rng);
    float *d_in, *d_out, *ws = nullptr;
    int wsc = 0;
    cudaMalloc(&d_in, in.size() * 4); cudaMalloc(&d_out, in.size() * 4);
    cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    for (int s = 0; s < 2; s++) {
        int N = Ns[s];
        printf("N=%d:\n", N);
        // v0
        {
            cudaMemcpy(d_out, in.data(), N * 4, cudaMemcpyHostToDevice);
            v0_run(d_in, d_out, N, &ws, &wsc);
            std::vector<float> got(N);
            cudaMemcpy(got.data(), d_out, N * 4, cudaMemcpyDeviceToHost);
            double acc = 0, worst = 0; bool ok = true;
            for (int i = 0; i < N; i++) {
                acc += in[i];
                double d = fabs((double)got[i] - acc) / (0.01 + 0.01 * fabs(acc));
                if (d > worst) worst = d;
                if (d > 1) ok = false;
            }
            if (!ok) {
                int shown = 0;
                acc = 0;
                for (int i = 0; i < N && shown < 3; i++) {
                    acc += in[i];
                    double d = fabs((double)got[i] - acc) / (0.01 + 0.01 * fabs(acc));
                    if (d > 1) { printf("    first-bad i=%d got=%.3f ref=%.3f\n", i, got[i], acc); shown++; }
                }
                printf("  v0 WRONG (worst %.4f)\n", worst); continue;
            }
            float ms = timed(v0_run, d_in, d_out, N, &ws, &wsc);
            if (ms >= 0)
                printf("  v0 per-call malloc/Free     %8.4f ms  (%7.1f GB/s)\n", ms, 8.0 * N / 1e9 / (ms / 1e3));
        }
        // v1
        {
            cudaMemcpy(d_out, in.data(), N * 4, cudaMemcpyHostToDevice);
            v1_run(d_in, d_out, N, &ws, &wsc);
            std::vector<float> got(N);
            cudaMemcpy(got.data(), d_out, N * 4, cudaMemcpyDeviceToHost);
            double acc = 0, worst = 0; bool ok = true;
            for (int i = 0; i < N; i++) {
                acc += in[i];
                double d = fabs((double)got[i] - acc) / (0.01 + 0.01 * fabs(acc));
                if (d > worst) worst = d;
                if (d > 1) ok = false;
            }
            if (!ok) { printf("  v1 WRONG (worst %.4f)\n", worst); continue; }
            float ms = timed(v1_run, d_in, d_out, N, &ws, &wsc);
            if (ms >= 0)
                printf("  v1 cached workspace         %8.4f ms  (%7.1f GB/s)\n", ms, 8.0 * N / 1e9 / (ms / 1e3));
        }
    }
    cudaFree(d_in); cudaFree(d_out);
    if (ws) cudaFree(ws);
    return 0;
}
