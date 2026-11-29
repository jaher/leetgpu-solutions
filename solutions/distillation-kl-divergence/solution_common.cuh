// Distillation KL divergence (LeetGPU #150, medium): forward KL(teacher || student)
// per row of (N, V) fp32 logits with temperature softening. Perf shape N=2048,
// V=128256 (2.1 GB read — the whole problem is one streaming pass per row).
//
// Design: one block per row, ONLINE softmax state carried per element-strided scan:
//   per-thread running (ma, La, S) and (mb, Lb) over its strided columns, where
//   S accumulates exp(a - ma)*(a - b); on each new max the running state rescales by
//   exp(m_old - m_new) (the standard online-softmax rescue). A butterfly merge folds
//   the 32 per-lane states, then a small smem merge folds 8 warps. Finally:
//     KL = S/La + (mb - ma) + log(Lb/La)
//   (derivation: KL = Σ p (log p - log q) with p = e^{a-ma}/La,
//    log p = a - ma - log La, log q = b - mb - log Lb  =>
//    KL = Σ p (a-b) + (mb-ma) + log(Lb/La) = S/La + mb - ma + log(Lb/La)).
//   Stable by construction: every exponential's argument is ≤ 0.
#include <cuda_runtime.h>

__device__ __forceinline__ void kld_merge(float& ma, float& La, float& S,
                                          float& mb, float& Lb) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float oa = __shfl_xor_sync(0xffffffffu, ma, off);
        float oLa = __shfl_xor_sync(0xffffffffu, La, off);
        float oS = __shfl_xor_sync(0xffffffffu, S, off);
        float ob = __shfl_xor_sync(0xffffffffu, mb, off);
        float oLb = __shfl_xor_sync(0xffffffffu, Lb, off);
        float mna = fmaxf(ma, oa);
        float mnb = fmaxf(mb, ob);
        float sa = __expf(ma - mna), soa = __expf(oa - mna);
        float sb = __expf(mb - mnb), sob = __expf(ob - mnb);
        La = La * sa + oLa * soa;
        S = S * sa + oS * soa;
        Lb = Lb * sb + oLb * sob;
        ma = mna;
        mb = mnb;
    }
}

__global__ void __launch_bounds__(256)
kl_kernel(const float* __restrict__ teacher, const float* __restrict__ student,
          float* __restrict__ kl, int N, int V, float inv_T) {
    __shared__ float s_st[5][32];   // ma, La, S, mb, Lb warp partials
    int row = blockIdx.x;
    if (row >= N) return;
    const float* a = teacher + (size_t)row * V;
    const float* b = student + (size_t)row * V;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float ma = -INFINITY, La = 0.0f, S = 0.0f;
    float mb = -INFINITY, Lb = 0.0f;
    for (int j = tid; j < V; j += blockDim.x) {
        float av = a[j] * inv_T;
        float bv = b[j] * inv_T;
        float mna = fmaxf(ma, av);
        float mnb = fmaxf(mb, bv);
        float ea = __expf(av - mna);
        float sa = (ma == -INFINITY) ? 0.0f : __expf(ma - mna);
        La = La * sa + ea;
        S = S * sa + ea * (av - bv);
        ma = mna;
        float eb = __expf(bv - mnb);
        float sb = (mb == -INFINITY) ? 0.0f : __expf(mb - mnb);
        Lb = Lb * sb + eb;
        mb = mnb;
    }
    kld_merge(ma, La, S, mb, Lb);
    if (lane == 0) {
        s_st[0][warp] = ma; s_st[1][warp] = La; s_st[2][warp] = S;
        s_st[3][warp] = mb; s_st[4][warp] = Lb;
    }
    __syncthreads();
    if (warp == 0) {
        float t_ma = (lane < 8) ? s_st[0][lane] : -INFINITY;
        float t_La = (lane < 8) ? s_st[1][lane] : 0.0f;
        float t_S = (lane < 8) ? s_st[2][lane] : 0.0f;
        float t_mb = (lane < 8) ? s_st[3][lane] : -INFINITY;
        float t_Lb = (lane < 8) ? s_st[4][lane] : 0.0f;
        kld_merge(t_ma, t_La, t_S, t_mb, t_Lb);
        if (lane == 0) {
            float v = t_S / t_La + (t_mb - t_ma) + __logf(t_Lb / t_La);
            kl[row] = v;
        }
    }
}

// teacher_logits, student_logits, kl are device pointers
extern "C" void solve(const float* teacher_logits, const float* student_logits, float* kl, int N,
                      int V, float temperature) {
    float inv_T = 1.0f / temperature;
    kl_kernel<<<N, 256>>>(teacher_logits, student_logits, kl, N, V, inv_T);
    cudaDeviceSynchronize();
}
