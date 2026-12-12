// Adder Transformer inference (LeetGPU #76, medium): batched autoregressive decode
// of a 10-parameter, hidden-dim-2 transformer that adds two 10-digit numbers.
// Prompts [batch, 31] int32; output [batch, 11, 10] logits; perf shape batch=100k.
//
// Design: one thread per batch element. Causal structure means positions <= L have
// fixed hidden states once computed, so the prompt (31 tokens) is processed once
// with a KV cache, then each of the 11 decode steps computes only the new token's
// hidden state (attending to the cache + itself). Per element ~42 attention rows
// of O(42) work — ~2k flops, trivial; the whole kernel is launch-bound, batch
// parallelism carries it.
//
// Math (per the challenge statement, in exact order):
//   e(d)      = [w0 - w1*d^2, -d]
//   UnitRMS(x)= x / sqrt(mean(x^2) + 1e-6)      (mean over the 2 components)
//   Q         = [h0*q0, h0*q1];  K = [h0, 0];  V = [h1*v0, 0]
//   Q,K unit-RMS then RoPE(p) with w = 2*pi/19
//   scale     = (1/sqrt(2)) * S2,  S2 = ln(10) / (sqrt(2)*(cos(0.3w) - cos(0.7w)))
//   attn      = softmax_causal(Q·K * scale) . V
//   h        += [0, attn0]                       (output proj is [attn0,attn1]->[0,attn0])
//   n         = UnitRMS(h); g0 = n0*a + n1*c; g1 = n0*(a - c/1000) + n1*c
//   mix       = SiLU([g0,g1]) * [n0, n0]          (up = [base, base], base = n0)
//   h        += [0, carry*(mix1 - mix0)]
//   final     = UnitRMS(h_last) * [n0w, n1w]      (norm weights at offsets 8,9)
//   logits[d] = f0*(w0 - w1*d^2) + f1*(-d)       (tied embedding dot)
#include <cuda_runtime.h>

__device__ __forceinline__ float unit_rms(float x0, float x1) {
    return rsqrtf(0.5f * (x0 * x0 + x1 * x1) + 1e-6f);
}
__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }

__global__ void adder_decode_kernel(const int* __restrict__ prompts, float* __restrict__ output,
                                    const float* __restrict__ w, int batch_size) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) return;
    const int* p = prompts + (size_t)b * 31;
    float w0 = w[0], w1 = w[1], q0 = w[2], q1 = w[3], v0 = w[4];
    float a = w[5], c = w[6], carry = w[7], n0w = w[8], n1w = w[9];
    const float om = 2.0f * 3.14159265358979f / 19.0f;
    const float S2 = logf(10.0f) / (sqrtf(2.0f) * (cosf(0.3f * om) - cosf(0.7f * om)));
    const float scale = (float)(1.0 / sqrt(2.0)) * S2;

    // KV cache: post-QK-norm+RoPE K (2 floats) and V (2) per pos. The hidden
    // stream h is NOT stored per position — only h[pos-1] (the previous
    // iteration's value) is ever read (the decode step reads h[pos-1], and the
    // loops are sequential), so it lives in a 2-float register pair instead of
    // a 42x2 local-memory array. ROUND-27: drops 84 floats (336 B) of the stack
    // frame's local-memory traffic.
    float Kc[42][2], Vc[42][2];
    float h_prev0 = 0.0f, h_prev1 = 0.0f;

    // ---- prompt forward: 31 positions ----
    for (int pos = 0; pos < 31; pos++) {
        int d = p[pos];
        float e0 = w0 - w1 * (float)d * (float)d;
        float e1 = -(float)d;
        float inv = unit_rms(e0, e1);
        float h0 = e0 * inv, h1 = e1 * inv;         // normed input to attention
        // Q, K, V projections
        float qr0 = h0 * q0, qr1 = h0 * q1;
        float kr0 = h0, kr1 = 0.0f;
        float vr0 = h1 * v0, vr1 = 0.0f;
        // QK-norm + RoPE at position pos
        float qi = unit_rms(qr0, qr1);
        float q0r = qr0 * qi, q1r = qr1 * qi;
        float ki = unit_rms(kr0, kr1);
        float k0r = kr0 * ki, k1r = kr1 * ki;
        float cs = cosf((float)pos * om), sn = sinf((float)pos * om);
        float Q0 = q0r * cs - q1r * sn, Q1 = q0r * sn + q1r * cs;
        float K0 = k0r * cs - k1r * sn, K1 = k0r * sn + k1r * cs;
        Kc[pos][0] = K0; Kc[pos][1] = K1;
        Vc[pos][0] = vr0; Vc[pos][1] = vr1;
        // causal attention over 0..pos — ONLINE softmax (single pass): the
        // two-pass form stored all scores in sc[42] (local memory) and read
        // Kc/Vc twice; this reads each Kc[t]/Vc[t] once and keeps no score
        // array. ROUND-27: the kernel is 75% attention (phase probe: 5.479 ->
        // 1.365 ms with the attention replaced by a constant) and the SASS shows
        // 135 LDL + 56 STL — the per-thread 42-pos cache lives in local memory
        // because pos/t are runtime loop bounds. Halving the Kc/Vc reads and
        // dropping sc[42] cuts the local-memory traffic in the hot loop.
        float mx = -INFINITY, denom = 0.0f, at0 = 0.0f;
        for (int t = 0; t <= pos; t++) {
            float s = (Q0 * Kc[t][0] + Q1 * Kc[t][1]) * scale;
            float mn = fmaxf(mx, s);
            float r = (mx == -INFINITY) ? 0.0f : __expf(mx - mn);
            float e = __expf(s - mn);
            denom = denom * r + e;
            at0 = at0 * r + e * Vc[t][0];
            mx = mn;
        }
        at0 /= denom;                                // attn1 = 0 by construction
        // pre-norm residual: h = h_in + [0, attn0], h_in = RAW embedding (step 2's
        // norm feeds attention only)
        float f0 = e0, f1 = e1;
        f1 += at0;
        // MLP on unit-RMS of the post-attention hidden
        float mn = unit_rms(f0, f1);
        float mh0 = f0 * mn, mh1 = f1 * mn;
        float g0 = mh0 * a + mh1 * c;
        float g1 = mh0 * (a - c / 1000.0f) + mh1 * c;
        float mix0 = silu(g0) * mh0;     // up = [base, base], base = mh0
        float mix1 = silu(g1) * mh0;
        f1 += carry * (mix1 - mix0);     // MLP(h) = [0, carry*(mix1-mix0)]
        h_prev0 = f0; h_prev1 = f1;
    }
    // ---- 11 decode steps ----
    for (int step = 0; step < 11; step++) {
        int pos = 31 + step;
        // last hidden -> logits (final RMSNorm with weight)
        float f0 = h_prev0, f1 = h_prev1;
        float inv = unit_rms(f0, f1);
        float o0 = f0 * inv * n0w, o1 = f1 * inv * n1w;
        // logits over 10 digits + argmax
        int best = 0; float bestv = -INFINITY;
        for (int d = 0; d < 10; d++) {
            float v = o0 * (w0 - w1 * (float)d * (float)d) + o1 * (-(float)d);
            output[((size_t)b * 11 + step) * 10 + d] = v;
            if (v > bestv) { bestv = v; best = d; }
        }
        // append argmax token, run its position (same math as prompt, at pos)
        float e0 = w0 - w1 * (float)best * (float)best;
        float e1 = -(float)best;
        float einv = unit_rms(e0, e1);
        float h0 = e0 * einv, h1 = e1 * einv;
        float qr0 = h0 * q0, qr1 = h0 * q1;
        float kr0 = h0, kr1 = 0.0f;
        float vr0 = h1 * v0, vr1 = 0.0f;
        float qi = unit_rms(qr0, qr1);
        float q0r = qr0 * qi, q1r = qr1 * qi;
        float ki = unit_rms(kr0, kr1);
        float k0r = kr0 * ki, k1r = kr1 * ki;
        float cs = cosf((float)pos * om), sn = sinf((float)pos * om);
        float Q0 = q0r * cs - q1r * sn, Q1 = q0r * sn + q1r * cs;
        float K0 = k0r * cs - k1r * sn, K1 = k0r * sn + k1r * cs;
        Kc[pos][0] = K0; Kc[pos][1] = K1;
        Vc[pos][0] = vr0; Vc[pos][1] = vr1;
        float mx = -INFINITY, denom = 0.0f, at0 = 0.0f;
        for (int t = 0; t <= pos; t++) {
            float s = (Q0 * Kc[t][0] + Q1 * Kc[t][1]) * scale;
            float mn = fmaxf(mx, s);
            float r = (mx == -INFINITY) ? 0.0f : __expf(mx - mn);
            float e = __expf(s - mn);
            denom = denom * r + e;
            at0 = at0 * r + e * Vc[t][0];
            mx = mn;
        }
        at0 /= denom;
        float f0n = e0, f1n = e1;
        f1n += at0;
        float mn = unit_rms(f0n, f1n);
        float mh0 = f0n * mn, mh1 = f1n * mn;
        float g0 = mh0 * a + mh1 * c;
        float g1 = mh0 * (a - c / 1000.0f) + mh1 * c;
        float mix0 = silu(g0) * mh0;
        float mix1 = silu(g1) * mh0;
        f1n += carry * (mix1 - mix0);
        h_prev0 = f0n; h_prev1 = f1n;
    }
}

// prompts, output, weights are device pointers
extern "C" void solve(const int* prompts, float* output, const float* weights, int batch_size) {
    int threads = 256;
    adder_decode_kernel<<<(batch_size + threads - 1) / threads, threads>>>(
        prompts, output, weights, batch_size);
    cudaDeviceSynchronize();
}
