// Variant bench for softmax (measurement harness, not shipped).
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <vector>
#include <random>
namespace cg = cooperative_groups;

struct Part { float m; float L; };

__device__ inline void online_mL(const float* __restrict__ x, int begin, int end,
                                 float* m_out, float* L_out) {
    float m = -INFINITY, L = 0.0f;
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        float v = x[i];
        float mn = fmaxf(m, v);
        L = L * __expf(m - mn) + __expf(v - mn);
        m = mn;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float mo = __shfl_down_sync(0xffffffffu, m, off);
        float Lo = __shfl_down_sync(0xffffffffu, L, off);
        float mn = fmaxf(m, mo);
        L = (mn == -INFINITY) ? 0.0f : L * __expf(m - mn) + Lo * __expf(mo - mn);
        m = mn;
    }
    __shared__ float sm[32], sL[32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nw = (blockDim.x + 31) / 32;
    if (lane == 0) { sm[warp] = m; sL[warp] = L; }
    __syncthreads();
    if (warp == 0) {
        m = (lane < nw) ? sm[lane] : -INFINITY;
        L = (lane < nw) ? sL[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float mo = __shfl_down_sync(0xffffffffu, m, off);
            float Lo = __shfl_down_sync(0xffffffffu, L, off);
            float mn = fmaxf(m, mo);
            L = (mn == -INFINITY) ? 0.0f : L * __expf(m - mn) + Lo * __expf(mo - mn);
            m = mn;
        }
        if (lane == 0) { *m_out = m; *L_out = L; }
    }
}

__global__ void pass1_kernel(const float* __restrict__ x, Part* __restrict__ parts, int N) {
    int block = blockIdx.x;
    int begin = (int)((long long)block * N / gridDim.x);
    int end   = (int)((long long)(block + 1) * N / gridDim.x);
    float m, L;
    online_mL(x, begin, end, &m, &L);
    if (threadIdx.x == 0) { parts[block].m = m; parts[block].L = L; }
}
__global__ void pass1_f4_kernel(const float4* __restrict__ x4, Part* __restrict__ parts, int N4) {
    int block = blockIdx.x;
    int begin = (int)((long long)block * N4 / gridDim.x);
    int end   = (int)((long long)(block + 1) * N4 / gridDim.x);
    float m = -INFINITY, L = 0.0f;
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        float4 v = x4[i];
        float fmax4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
        float mn = fmaxf(m, fmax4);
        L = L * __expf(m - mn)
          + __expf(v.x - mn) + __expf(v.y - mn) + __expf(v.z - mn) + __expf(v.w - mn);
        m = mn;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float mo = __shfl_down_sync(0xffffffffu, m, off);
        float Lo = __shfl_down_sync(0xffffffffu, L, off);
        float mn = fmaxf(m, mo);
        L = (mn == -INFINITY) ? 0.0f : L * __expf(m - mn) + Lo * __expf(mo - mn);
        m = mn;
    }
    __shared__ float sm[32], sL[32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nw = (blockDim.x + 31) / 32;
    if (lane == 0) { sm[warp] = m; sL[warp] = L; }
    __syncthreads();
    if (warp == 0) {
        m = (lane < nw) ? sm[lane] : -INFINITY;
        L = (lane < nw) ? sL[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float mo = __shfl_down_sync(0xffffffffu, m, off);
            float Lo = __shfl_down_sync(0xffffffffu, L, off);
            float mn = fmaxf(m, mo);
            L = (mn == -INFINITY) ? 0.0f : L * __expf(m - mn) + Lo * __expf(mo - mn);
            m = mn;
        }
        if (lane == 0) { parts[block].m = m; parts[block].L = L; }
    }
}
__global__ void reduce_parts_kernel(const Part* __restrict__ parts, float* __restrict__ m_out,
                                    float* __restrict__ inv_L_out, int nb) {
    float m = -INFINITY, L = 0.0f;
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
        float mn = fmaxf(m, parts[i].m);
        L = L * __expf(m - mn) + parts[i].L * __expf(parts[i].m - mn);
        m = mn;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float mo = __shfl_down_sync(0xffffffffu, m, off);
        float Lo = __shfl_down_sync(0xffffffffu, L, off);
        float mn = fmaxf(m, mo);
        L = (mn == -INFINITY) ? 0.0f : L * __expf(m - mn) + Lo * __expf(mo - mn);
        m = mn;
    }
    __shared__ float sm[32], sL[32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nw = (blockDim.x + 31) / 32;
    if (lane == 0) { sm[warp] = m; sL[warp] = L; }
    __syncthreads();
    if (warp == 0) {
        m = (lane < nw) ? sm[lane] : -INFINITY;
        L = (lane < nw) ? sL[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float mo = __shfl_down_sync(0xffffffffu, m, off);
            float Lo = __shfl_down_sync(0xffffffffu, L, off);
            float mn = fmaxf(m, mo);
            L = (mn == -INFINITY) ? 0.0f : L * __expf(m - mn) + Lo * __expf(mo - mn);
            m = mn;
        }
        if (lane == 0) { *m_out = m; *inv_L_out = 1.0f / L; }
    }
}
__global__ void pass2_kernel(const float* __restrict__ x, float* __restrict__ out,
                             const float* __restrict__ m_p, const float* __restrict__ inv_L_p,
                             int N) {
    float m = *m_p, invL = *inv_L_p;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = __expf(x[i] - m) * invL;
}
__global__ void pass2_f4_kernel(const float4* __restrict__ x4, float4* __restrict__ out4,
                                const float* __restrict__ m_p, const float* __restrict__ inv_L_p,
                                int N4) {
    float m = *m_p, invL = *inv_L_p;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N4) {
        float4 v = x4[i];
        out4[i] = make_float4(__expf(v.x - m) * invL, __expf(v.y - m) * invL,
                              __expf(v.z - m) * invL, __expf(v.w - m) * invL);
    }
}

// fused cooperative: pass1 + grid.sync + pass2 in ONE launch
__global__ void fused_kernel(const float* __restrict__ x, float* __restrict__ out,
                             Part* __restrict__ parts, float* __restrict__ m_p,
                             float* __restrict__ inv_L_p, int N, int nb) {
    cg::grid_group grid = cg::this_grid();
    int block = blockIdx.x;
    int begin = (int)((long long)block * N / gridDim.x);
    int end   = (int)((long long)(block + 1) * N / gridDim.x);
    float m, L;
    online_mL(x, begin, end, &m, &L);
    if (threadIdx.x == 0) { parts[block].m = m; parts[block].L = L; }
    grid.sync();
    if (blockIdx.x == 0 && threadIdx.x < 256) {
        // block 0 folds partials (reuse reduce logic inline, 256 threads)
        float mm = -INFINITY, LL = 0.0f;
        for (int i = threadIdx.x; i < nb; i += blockDim.x) {
            float mn = fmaxf(mm, parts[i].m);
            LL = LL * __expf(mm - mn) + parts[i].L * __expf(parts[i].m - mn);
            mm = mn;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float mo = __shfl_down_sync(0xffffffffu, mm, off);
            float Lo = __shfl_down_sync(0xffffffffu, LL, off);
            float mn = fmaxf(mm, mo);
            LL = (mn == -INFINITY) ? 0.0f : LL * __expf(mm - mn) + Lo * __expf(mo - mn);
            mm = mn;
        }
        __shared__ float sm[32], sL[32];
        int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        int nw = (blockDim.x + 31) / 32;
        if (lane == 0) { sm[warp] = mm; sL[warp] = LL; }
        __syncthreads();
        if (warp == 0) {
            mm = (lane < nw) ? sm[lane] : -INFINITY;
            LL = (lane < nw) ? sL[lane] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float mo = __shfl_down_sync(0xffffffffu, mm, off);
                float Lo = __shfl_down_sync(0xffffffffu, LL, off);
                float mn = fmaxf(mm, mo);
                LL = (mn == -INFINITY) ? 0.0f : LL * __expf(mm - mn) + Lo * __expf(mo - mn);
                mm = mn;
            }
            if (lane == 0) { *m_p = mm; *inv_L_p = 1.0f / LL; }
        }
    }
    grid.sync();
    float mm = *m_p, invL = *inv_L_p;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x)
        out[i] = __expf(x[i] - mm) * invL;
}

static float timed(void (*fn)(void*), void* ctx, int N) {
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
            cudaEventRecord(t0);
            fn(ctx);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("  FAIL: %s\n", cudaGetErrorString(e)); cudaGetLastError(); return -1; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    double bytes = 12.0 * N;
    printf("  %-40s %8.4f ms  (%7.1f GB/s eff)\n", "", best, bytes / 1e9 / (best / 1e3));
    return best;
}

struct Ctx {
    const float* x; float* out; Part* parts; float* m_p; float* invL_p;
    int N; int nb; int nb_f4;
};

static void v0_fn(void* p) {
    Ctx* c = (Ctx*)p;
    Part* parts; float* m_p; float* invL_p;
    cudaMalloc(&parts, c->nb * sizeof(Part));
    cudaMalloc(&m_p, 4); cudaMalloc(&invL_p, 4);
    pass1_kernel<<<c->nb, 256>>>(c->x, parts, c->N);
    reduce_parts_kernel<<<1, 256>>>(parts, m_p, invL_p, c->nb);
    pass2_kernel<<<(c->N + 255) / 256, 256>>>(c->x, c->out, m_p, invL_p, c->N);
    cudaDeviceSynchronize();
    cudaFree(parts); cudaFree(m_p); cudaFree(invL_p);
}
static void v1_fn(void* p) {
    Ctx* c = (Ctx*)p;
    pass1_kernel<<<c->nb, 256>>>(c->x, c->parts, c->N);
    reduce_parts_kernel<<<1, 256>>>(c->parts, c->m_p, c->invL_p, c->nb);
    pass2_kernel<<<(c->N + 255) / 256, 256>>>(c->x, c->out, c->m_p, c->invL_p, c->N);
}
static void v2_fn(void* p) {
    Ctx* c = (Ctx*)p;
    pass1_f4_kernel<<<c->nb_f4, 256>>>(reinterpret_cast<const float4*>(c->x), c->parts, c->N / 4);
    reduce_parts_kernel<<<1, 256>>>(c->parts, c->m_p, c->invL_p, c->nb_f4);
    pass2_f4_kernel<<<(c->N / 4 + 255) / 256, 256>>>(reinterpret_cast<const float4*>(c->x),
        reinterpret_cast<float4*>(c->out), c->m_p, c->invL_p, c->N / 4);
}
static void v3_fn(void* p) {
    Ctx* c = (Ctx*)p;
    void* args[] = {&c->x, &c->out, &c->parts, &c->m_p, &c->invL_p, &c->N, &c->nb};
    cudaLaunchCooperativeKernel((void*)fused_kernel, dim3(c->nb), dim3(256), args, 0, 0);
}
int main() {
    int Ns[2] = {500000, 1 << 24};
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> in(1 << 24);
    for (auto& v : in) v = nd(rng);
    float *d_in, *d_out, *m_p, *invL_p;
    Part* parts;
    cudaMalloc(&d_in, in.size() * 4); cudaMalloc(&d_out, in.size() * 4);
    cudaMalloc(&parts, 4096 * sizeof(Part)); cudaMalloc(&m_p, 4); cudaMalloc(&invL_p, 4);
    cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    int dev, sms;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    for (int s = 0; s < 2; s++) {
        int N = Ns[s];
        printf("N=%d:\n", N);
        Ctx c;
        c.x = d_in; c.out = d_out; c.parts = parts; c.m_p = m_p; c.invL_p = invL_p; c.N = N;
        c.nb = (N + 256 * 32 - 1) / (256 * 32); if (c.nb > 1024) c.nb = 1024; if (c.nb < 1) c.nb = 1;
        c.nb_f4 = (N / 4 + 256 * 32 - 1) / (256 * 32); if (c.nb_f4 > 1024) c.nb_f4 = 1024; if (c.nb_f4 < 1) c.nb_f4 = 1;
        printf("  v0 shipped (3 launches + mallocs)");
        timed(v0_fn, &c, N);
        printf("  v1 cached workspaces          ");
        timed(v1_fn, &c, N);
        printf("  v2 float4 pass1+pass2         ");
        timed(v2_fn, &c, N);
        if (N / 256 <= (unsigned)sms * 32) {
            printf("  v3 fused cooperative          ");
            timed(v3_fn, &c, N);
        } else {
            printf("  v3 fused cooperative: skipped (grid %d > SM capacity)\n", c.nb);
        }
        // v3 correctness spot check
        {
            std::vector<float> got(N);
            cudaMemcpy(got.data(), d_out, N * 4, cudaMemcpyDeviceToHost);
            double mx = -1e30; for (int i = 0; i < N; i++) if (in[i] > mx) mx = in[i];
            double L = 0; for (int i = 0; i < N; i++) L += exp(in[i] - mx);
            double worst = 0;
            for (int i = 0; i < N; i++) {
                double ref = exp(in[i] - mx) / L;
                double d = fabs(got[i] - ref) / (1e-4 + 1e-4 * fabs(ref));
                if (d > worst) worst = d;
            }
            printf("    (last variant err/tol: %.4f %s)\n", worst, worst <= 1 ? "OK" : "FAIL");
        }
    }
    cudaFree(d_in); cudaFree(d_out); cudaFree(parts); cudaFree(m_p); cudaFree(invL_p);
    return 0;
}
