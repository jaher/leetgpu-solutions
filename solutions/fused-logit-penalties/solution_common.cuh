// Fused Logit Penalties (LeetGPU #121, medium): per-request repetition / frequency /
// presence penalties over a B x V logit matrix, applied in that order, with per-request
// histories (prompt P and generated G token ids; -1 = padding, ignored).
//
// Design: two passes.
//   1. count: zero a packed B x V scratch (bit 30 = seen in prompt OR generated, low
//      bits = count in generated only), then scatter: one thread per history slot —
//      output tokens do atomicAdd(1) + atomicOr(seen), prompt tokens atomicOr(seen).
//      393k atomics max at the perf shape — negligible against the 268 MB logit stream.
//   2. apply: one thread per (b, v): z = logits[b][v];
//      if seen: z = z > 0 ? z / r : z * r; z -= f * count; if count > 0: z -= p.
// The order matters (repetition before the additive penalties) and the seen-set
// (prompt+generated) is deliberately wider than the counted-set (generated only).
#include <cuda_runtime.h>

#define SEEN_BIT 0x40000000u
#define CNT_MASK 0x3FFFFFFFu

// scatter: threads over all B x (P+G) slots
__global__ void count_kernel(const int* __restrict__ prompt_tokens,
                             const int* __restrict__ output_tokens,
                             int* __restrict__ scratch, int B, int V, int P, int G) {
    int row = blockIdx.y;                    // request
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int* srow = scratch + (size_t)row * V;
    for (int t = i; t < P; t += stride) {
        int tok = prompt_tokens[(size_t)row * P + t];
        if (tok >= 0) atomicOr(&srow[tok], (int)SEEN_BIT);
    }
    for (int t = i; t < G; t += stride) {
        int tok = output_tokens[(size_t)row * G + t];
        if (tok >= 0) {
            atomicAdd(&srow[tok], 1);
            atomicOr(&srow[tok], (int)SEEN_BIT);
        }
    }
}

__global__ void apply_kernel(const float* __restrict__ logits,
                             const float* __restrict__ presence_penalty,
                             const float* __restrict__ frequency_penalty,
                             const float* __restrict__ repetition_penalty,
                             const int* __restrict__ scratch, float* __restrict__ output,
                             int B, int V) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int total = B * V;
    for (int i = idx; i < total; i += stride) {
        int b = i / V;
        int packed = scratch[i];
        float z = logits[i];
        int cnt = packed & (int)CNT_MASK;
        if (packed & (int)SEEN_BIT) {
            float r = repetition_penalty[b];
            z = (z > 0.0f) ? z / r : z * r;
        }
        if (cnt > 0) {
            z -= frequency_penalty[b] * (float)cnt;
            z -= presence_penalty[b];
        }
        output[i] = z;
    }
}

// float4 apply. T59 note: the vectorization unit is a 4-column group
// inside one (b,V) row, addressed as logits + (b*v4 + v/4)*4 — this flat
// addressing is only equal to b*V + v when V % 4 == 0, and for V % 4 != 0
// every row base b*V is itself misaligned, so float4 row groups would
// fault. V % 4 != 0 therefore takes the scalar apply kernel as an
// ALIGNMENT FALLBACK (same class as a misaligned-range subarray sum),
// not an all-or-nothing downgrade: the perf shape V=128256 (V%4==0)
// always takes the float4 path.
__global__ void apply_kernel_f4(const float* __restrict__ logits,
                                const float* __restrict__ presence_penalty,
                                const float* __restrict__ frequency_penalty,
                                const float* __restrict__ repetition_penalty,
                                const int* __restrict__ scratch, float* __restrict__ output,
                                int B, int V) {
    int v4 = V / 4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int total = B * v4;
    for (int i = idx; i < total; i += stride) {
        int b = i / v4, v = (i - b * v4) * 4;
        const int4 pk = *(const int4*)(scratch + (size_t)b * V + v);
        const float4 lg = *(const float4*)(logits + (size_t)i * 4);
        float r = repetition_penalty[b];
        float f = frequency_penalty[b];
        float p = presence_penalty[b];
        float4 z;
        z.x = lg.x; z.y = lg.y; z.z = lg.z; z.w = lg.w;
        if (pk.x & (int)SEEN_BIT) z.x = (z.x > 0.0f) ? z.x / r : z.x * r;
        if (pk.y & (int)SEEN_BIT) z.y = (z.y > 0.0f) ? z.y / r : z.y * r;
        if (pk.z & (int)SEEN_BIT) z.z = (z.z > 0.0f) ? z.z / r : z.z * r;
        if (pk.w & (int)SEEN_BIT) z.w = (z.w > 0.0f) ? z.w / r : z.w * r;
        int cx = pk.x & (int)CNT_MASK, cy = pk.y & (int)CNT_MASK;
        int cz = pk.z & (int)CNT_MASK, cw = pk.w & (int)CNT_MASK;
        if (cx) { z.x -= f * (float)cx; z.x -= p; }
        if (cy) { z.y -= f * (float)cy; z.y -= p; }
        if (cz) { z.z -= f * (float)cz; z.z -= p; }
        if (cw) { z.w -= f * (float)cw; z.w -= p; }
        *(float4*)(output + (size_t)i * 4) = z;
    }
}

// logits, prompt_tokens, output_tokens, presence_penalty, frequency_penalty,
// repetition_penalty, output are device pointers
extern "C" void solve(const float* logits, const int* prompt_tokens, const int* output_tokens,
                      const float* presence_penalty, const float* frequency_penalty,
                      const float* repetition_penalty, float* output, int B, int V, int P, int G) {
    // scratch cached across calls (cudaMalloc/cudaFree per call cost ms-scale on GB10)
    static int* scratch = nullptr;
    static size_t cap = 0;
    size_t need = (size_t)B * V * sizeof(int);
    if (need > cap) {
        if (scratch) cudaFree(scratch);
        cudaMalloc(&scratch, need);
        cap = need;
    }
    cudaMemsetAsync(scratch, 0, need);
    int total = B * V;
    int threads = 256;
    dim3 grid(((P > G ? P : G) + threads - 1) / threads, B);
    count_kernel<<<grid, threads>>>(prompt_tokens, output_tokens, scratch, B, V, P, G);
    if (V % 4 == 0) {
        int total4 = B * (V / 4);
        apply_kernel_f4<<<(total4 + threads - 1) / threads, threads>>>(
            logits, presence_penalty, frequency_penalty, repetition_penalty, scratch,
            output, B, V);
    } else {
        apply_kernel<<<(total + threads - 1) / threads, threads>>>(
            logits, presence_penalty, frequency_penalty, repetition_penalty, scratch,
            output, B, V);
    }
    cudaDeviceSynchronize();
}
