// 3xTF32 via raw mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
// 128x128 tile, 8 warps; warp owns 16 rows x 128 cols via 16 m16n8 fragments.
#include <cuda_runtime.h>
#define MM_BM 128
#define MM_BN 128
#define MM_BK 16
__device__ __forceinline__ float to_tf32(float x) {
    float r; asm("cvt.rna.tf32.f32 %0, %1;" : "=f"(r) : "f"(x)); return r;
}
// mma m16n8k8 tf32: D = A(16x8) * B(8x8) + C
// A row-major: lane l holds a[0..3]: a0=A[l/4][(l%4)*2], a1=A[l/4+8][(l%4)*2],
//              a2=A[l/4][(l%4)*2+1], a3=A[l/4+8][(l%4)*2+1]
// B col-major(=k-major rows): lane l holds b[0..1]: b0=B[(l%4)*2][l/4],
//              b1=B[(l%4)*2+1][l/4]  (B is k x n, col-major => B[k][n] at n*ldb+k)
// C/D row-major: lane l holds c[0..3]: c0=C[l/4][(l%4)*2], c1=C[l/4][(l%4)*2+1],
//              c2=C[l/4+8][(l%4)*2], c3=C[l/4+8][(l%4)*2+1]
__device__ __forceinline__ void mma_tf32(float* d, const float* a, const float* b, const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
__global__ void __launch_bounds__(256)
mm_kernel(const float* __restrict__ A, const float* __restrict__ B,
          float* __restrict__ C, int M, int N, int K) {
    __shared__ float Ah_s[MM_BM][MM_BK];
    __shared__ float Al_s[MM_BM][MM_BK];
    __shared__ float Bh_s[MM_BK][MM_BN];   // B k-major: Bh_s[k][n]
    __shared__ float Bl_s[MM_BK][MM_BN];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.y * MM_BM;
    const int col0 = blockIdx.x * MM_BN;
    // warp grid: 8 warps x 16 rows; each warp covers all 128 cols with 16 frags
    float c[16][4];
    #pragma unroll
    for (int f = 0; f < 16; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) c[f][e] = 0.0f;
    const int g = lane >> 2, t = lane & 3;   // group/thread-in-group
    for (int k0 = 0; k0 < N; k0 += MM_BK) {
        // stage split tiles
        for (int idx = tid; idx < MM_BM * MM_BK; idx += 256) {
            int m = idx / MM_BK, k = idx % MM_BK;
            int gm = row0 + m, gk = k0 + k;
            float a = (gm < M && gk < N) ? A[(size_t)gm * N + gk] : 0.0f;
            float h = to_tf32(a);
            Ah_s[m][k] = h; Al_s[m][k] = a - h;
        }
        for (int idx = tid; idx < MM_BK * MM_BN; idx += 256) {
            int k = idx / MM_BN, n = idx % MM_BK == 0 ? (idx % MM_BN) : (idx % MM_BN);
            int gn = col0 + n, gk = k0 + k;
            float b = (gn < K && gk < N) ? B[(size_t)gk * K + gn] : 0.0f;
            float h = to_tf32(b);
            Bh_s[k][n] = h; Bl_s[k][n] = b - h;
        }
        __syncthreads();
        // fragments: A 16x8 (rows warp*16..+16, k 8-wide), B 8x8 (k, cols f*8)
        #pragma unroll
        for (int f = 0; f < 16; f++) {
            float ah[4], al[4], bh[2], bl[2];
            float t1[4] = {0,0,0,0}, t2[4] = {0,0,0,0};
            // A frag: rows r0=g, r0+8; cols kc0=t*2, +1 — from Ah_s
            #pragma unroll
            for (int ks = 0; ks < MM_BK; ks += 8) {
                // A frag (m16n8k8 tf32): a0=(g, t), a1=(g+8, t),
                // a2=(g, t+4), a3=(g+8, t+4)
                ah[0] = Ah_s[warp * 16 + g][ks + t];
                ah[1] = Ah_s[warp * 16 + g + 8][ks + t];
                ah[2] = Ah_s[warp * 16 + g][ks + t + 4];
                ah[3] = Ah_s[warp * 16 + g + 8][ks + t + 4];
                al[0] = Al_s[warp * 16 + g][ks + t];
                al[1] = Al_s[warp * 16 + g + 8][ks + t];
                al[2] = Al_s[warp * 16 + g][ks + t + 4];
                al[3] = Al_s[warp * 16 + g + 8][ks + t + 4];
                // B frag (k x n, n-major lanes): b0=(k=t, n=g), b1=(k=t+4, n=g)
                bh[0] = Bh_s[ks + t][f * 8 + g];
                bh[1] = Bh_s[ks + t + 4][f * 8 + g];
                bl[0] = Bl_s[ks + t][f * 8 + g];
                bl[1] = Bl_s[ks + t + 4][f * 8 + g];
                mma_tf32(c[f], ah, bh, c[f]);
                mma_tf32(t1, ah, bl, t1);
                mma_tf32(t2, al, bh, t2);
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) c[f][e] += t1[e] + t2[e];
        }
        __syncthreads();
    }
    // store: c[f][0..3]: rows g (0,1), g+8 (2,3); cols f*8 + t*2 + {0,1}
    #pragma unroll
    for (int f = 0; f < 16; f++) {
        int gm = row0 + warp * 16 + g;
        int gn = col0 + f * 8 + t * 2;
        if (gm < M && gn < K) {
            C[(size_t)gm * K + gn] = c[f][0];
            if (gn + 1 < K) C[(size_t)gm * K + gn + 1] = c[f][1];
        }
        int gm2 = gm + 8;
        if (gm2 < M && gn < K) {
            C[(size_t)gm2 * K + gn] = c[f][2];
            if (gn + 1 < K) C[(size_t)gm2 * K + gn + 1] = c[f][3];
        }
    }
}
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 grid((K + MM_BN - 1) / MM_BN, (M + MM_BM - 1) / MM_BM);
    mm_kernel<<<grid, 256>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
