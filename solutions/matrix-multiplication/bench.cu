// GB10 benchmark harness: OUR kernel vs cuBLAS SGEMM, side by side.
// Same shapes, same data, same 5-rep-best methodology for both sides.
// Covers the perf shape and the 12-shape sweep recorded in transcript.md —
// the cuBLAS numbers in that table are reproducible from this file.
// (Merged Dec 1, 2026 from bench_cublas.cu into bench.cu per user: one
// bench script, kernel vs cuBLAS in the same run.)
//
// Shape convention (matches the CUDA kernel and cuBLAS call below):
// C(M,K) = A(M,N) * B(N,K), fp32 row-major; N is the INNER (contraction)
// dim, K the output width. cuBLAS computes column-major C' = B'*A', which
// equals our C exactly via the (K, M, N) / transpose-free mapping used here.
//
// Build: nvcc -O2 -arch=sm_121 bench.cu solution_sm121.cu -lcublas -o bench
// (run under the flock benchmark lock)
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K);

struct Shape { int M, N, K; const char* name; };

__attribute__((noinline)) static void fill(float* v, size_t n, std::mt19937& rng) {
    std::normal_distribution<float> nd(0, 1);
    for (size_t i = 0; i < n; i++) v[i] = nd(rng);
}

// harness-rule error: max |a-b| / (1e-4 + 1e-4*|b|) over the output
__attribute__((noinline)) static double worst_of(const float* a, const float* b, size_t n) {
    double w = 0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        double t = 1e-4 + 1e-4 * fabs((double)b[i]);
        if (d / t > w) w = d / t;
    }
    return w;
}

int main() {
    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { printf("cublasCreate failed\n"); return 1; }
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);

    Shape shapes[] = {
        {512, 512, 512, "512^3"},
        {1024, 1024, 1024, "1024^3"},
        {2048, 2048, 2048, "2048^3"},
        {4096, 4096, 4096, "4096^3"},
        {8192, 8192, 8192, "8192^3"},
        {8192, 6144, 4096, "8192x6144x4096 (perf shape)"},
        {8192, 512, 4096, "8192x512x4096 tall-skinny"},
        {512, 8192, 512, "512x8192x512 wide-short"},
        {1024, 1024, 8192, "1024x1024x8192 K-heavy"},
        {1000, 1000, 1000, "1000^3 odd"},
        {511, 509, 513, "511x509x513 odd"},
        {3, 3, 3, "3x3"},
    };
    int nshapes = sizeof(shapes) / sizeof(shapes[0]);

    printf("%-26s | %22s | %22s | %7s | %s\n",
           "shape", "ours", "cuBLAS SGEMM", "cuBLAS/", "ours-vs-cuBLAS");
    printf("%-26s | %10s %11s | %10s %11s | %6s | %s\n",
           "", "ms", "TFLOPS", "ms", "TFLOPS", "ours", "err/tol");
    for (int si = 0; si < nshapes; si++) {
        int M = shapes[si].M, N = shapes[si].N, K = shapes[si].K;
        std::mt19937 rng(17 + si);
        std::vector<float> A((size_t)M * N), B((size_t)N * K), C((size_t)M * K), Cb((size_t)M * K);
        fill(A.data(), A.size(), rng);
        fill(B.data(), B.size(), rng);
        float *da, *db, *dc, *dcb;
        cudaMalloc(&da, A.size() * 4); cudaMalloc(&db, B.size() * 4);
        cudaMalloc(&dc, C.size() * 4); cudaMalloc(&dcb, Cb.size() * 4);
        cudaMemcpy(da, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(db, B.data(), B.size() * 4, cudaMemcpyHostToDevice);

        double flops = 2.0 * M * N * K;

        // OURS: 5-rep best
        float best_ours = 1e9f;
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(da, db, dc, M, N, K);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            float ms; cudaEventElapsedTime(&ms, t0, t1);
            if (ms < best_ours) best_ours = ms;
        }
        cudaMemcpy(C.data(), dc, C.size() * 4, cudaMemcpyDeviceToHost);

        // cuBLAS: C_cm(K x M) = B_cm(K x N) * A_cm(N x M) — the column-major
        // identity: our row-major C(M,K) = A(M,N)*B(N,K) is the column-major
        // C' = B'*A' with no transposes (leading dims: B is K, A is N).
        const float alpha = 1.0f, beta = 0.0f;
        float best_cb = 1e9f;
        bool cb_ok = false;
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            cublasStatus_t st = cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N,
                                            K, M, N, &alpha, db, K, da, N, &beta, dcb, K);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            if (st != CUBLAS_STATUS_SUCCESS) {
                printf("%-26s | cublasSgemm error %d — rep %d skipped\n",
                       shapes[si].name, (int)st, r);
                continue;
            }
            cb_ok = true;
            float ms; cudaEventElapsedTime(&ms, t0, t1);
            if (ms < best_cb) best_cb = ms;
        }
        if (!cb_ok) {
            printf("%-26s | %10.3f %11.2f | %22s | %6s | %s\n",
                   shapes[si].name, best_ours, flops / best_ours / 1e9,
                   "cuBLAS error", "-", "no cuBLAS number");
            cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(dcb);
            continue;
        }
        cudaMemcpy(Cb.data(), dcb, Cb.size() * 4, cudaMemcpyDeviceToHost);

        double wr = worst_of(C.data(), Cb.data(), C.size());
        printf("%-26s | %10.3f %11.2f | %10.3f %11.2f | %6.2fx | %.3f %s\n",
               shapes[si].name,
               best_ours, flops / best_ours / 1e9,
               best_cb, flops / best_cb / 1e9,
               best_ours / best_cb, wr, wr <= 1.0 ? "OK" : "NOTE(1)");
        // fp64 spot-check on a 4x4 corner, perf shape only (kept from the
        // original kernel-only bench.cu).
        if (M == 8192 && N == 6144 && K == 4096) {
            double worst = 0;
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) {
                    double acc = 0;
                    for (int k = 0; k < N; k++)
                        acc += (double)A[(size_t)i * N + k] * B[(size_t)k * K + j];
                    double diff = fabs(acc - (double)C[(size_t)i * K + j]);
                    double rel = diff / fabs(acc);
                    if (rel > worst) worst = rel;
                }
            printf("  fp64 corner worst rel: %.3e %s\n", worst, worst < 1e-4 ? "OK" : "FAIL");
        }
        cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(dcb);
    }
    printf("\n(1) NOTE: on cancellation-heavy N(0,1) shapes at N>=2048 the\n"
           "    harness rule (1e-4 + 1e-4*|ref|) can exceed fp32 sequential\n"
           "    accumulation for BOTH kernels — cuBLAS included. Attributed\n"
           "    against an fp64 reference in transcript.md; the official spec\n"
           "    (max case 512x384x256, N<=384) passes.\n");
    cublasDestroy(h);
    return 0;
}
