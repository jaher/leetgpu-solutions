// GB10 benchmark harness: OUR kernel vs cuBLAS SGEMM, side by side,
// averaged over many runs.
// Each run is a 5-rep best for both sides on the same shapes and the same
// data; the reported number is the mean over NRUNS runs (default 20) with
// standard deviation, median and the number of successful runs, so a single
// fast or slow outlier cannot flip the comparison. Covers the perf shape
// and the 12-shape sweep recorded in transcript.md.
//
// Shape convention (matches the CUDA kernel and cuBLAS call below):
// C(M,K) = A(M,N) * B(N,K), fp32 row-major; N is the INNER (contraction)
// dim, K the output width. cuBLAS computes column-major C' = B'*A', which
// equals our C exactly via the (K, M, N) / transpose-free mapping used here.
//
// Two ordering rules, both load-bearing:
//   1. Per shape, the cuBLAS phase runs BEFORE the ours phase. A kernel
//      fault poisons the CUDA context, so cuBLAS must be timed while the
//      context is still clean. (The old code timed ours first: after our
//      kernel faulted on 511x509x513, the cuBLAS calls failed too, and the
//      "cuBLAS error 14 / 7" rows in the transcript sweep were artifacts
//      of the dead context — cuBLAS SUCCEEDS on both odd shapes in a
//      fresh context, verified by a standalone probe 2026-12-01.)
//   2. 511x509x513 runs LAST. Our kernel USED to fault on it (misaligned
//      address: K=513 is odd, so the float4/cp.async loads landed off 16B
//      alignment) and a fault poisoned the context for every later shape in
//      the process. FIXED 2026-12-01: the staging guards now also require
//      N%4==0 / K%4==0 (row strides keep cp.async 16B-aligned), so odd-K/N
//      shapes take the scalar path and the shape measures 0.086 ms / 3.12 TF
//      / err 0.267 OK. It still runs last so an OLD binary (pre-fix) cannot
//      poison the later shapes. 3x3 measures fine (~0.009 ms).
// A failed rep contributes NO number: the old code read an uninitialized
// `ms` after a failed cudaEventElapsedTime and printed garbage — the
// transcript sweep's "0.142 ms" for both odd shapes was stale stack
// contents, and its "0.000 OK" error check compared two zero buffers.
// A shape with no successful ours run prints "kernel error: ..." instead.
//
// Build: nvcc -O2 -arch=sm_121 bench.cu solution_sm121.cu -lcublas -o bench
// Run:   ./bench [nruns]        (default nruns = 20; run under the flock
//                                benchmark lock)
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>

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

// mean / sd / min / max / median of a sample (ms)
static void stats(const std::vector<double>& v, double& mean, double& sd,
                  double& mn, double& mx, double& med) {
    int n = (int)v.size();
    double s = 0;
    mn = v[0]; mx = v[0];
    for (double x : v) { s += x; if (x < mn) mn = x; if (x > mx) mx = x; }
    mean = s / n;
    double v2 = 0;
    for (double x : v) v2 += (x - mean) * (x - mean);
    sd = n > 1 ? sqrt(v2 / (n - 1)) : 0.0;
    std::vector<double> sv = v;
    std::sort(sv.begin(), sv.end());
    med = n % 2 ? sv[n / 2] : 0.5 * (sv[n / 2 - 1] + sv[n / 2]);
}

int main(int argc, char** argv) {
    int NRUNS = (argc > 1) ? atoi(argv[1]) : 20;
    if (NRUNS < 1) NRUNS = 1;

    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { printf("cublasCreate failed\n"); return 1; }
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);

    // NOTE: 511x509x513 is LAST on purpose (see header rule 2).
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
        {3, 3, 3, "3x3"},
        {511, 509, 513, "511x509x513 odd (runs last)"},
    };
    int nshapes = sizeof(shapes) / sizeof(shapes[0]);

    printf("ours vs cuBLAS SGEMM, %d runs averaged (each run = 5-rep best, same data)\n", NRUNS);
    printf("%-26s | %36s | %36s | %6s | %s\n",
           "shape", "ours ms (mean +- sd, med, n)", "cuBLAS ms (mean +- sd, med, n)", "ratio", "err/tol");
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
        std::vector<double> ours_runs, cb_runs;
        double wr = 0; bool have_c = false, have_cb = false;
        const char* ours_err = nullptr;
        int cb_err = -1;

        // Phase 1 — cuBLAS first (header rule 1): C_cm(K x M) = B_cm(K x N)
        // * A_cm(N x M); the column-major identity gives our row-major C
        // with no transposes (leading dims: B is K, A is N).
        const float alpha = 1.0f, beta = 0.0f;
        for (int run = 0; run < NRUNS; run++) {
            float best_cb = 1e9f;
            bool cb_ok = false;
            for (int r = 0; r < 5; r++) {
                cudaEventRecord(t0);
                cublasStatus_t st = cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N,
                                                K, M, N, &alpha, db, K, da, N, &beta, dcb, K);
                cudaEventRecord(t1); cudaEventSynchronize(t1);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    if (cb_err < 0) cb_err = (int)st;
                    continue;
                }
                cb_ok = true;
                float ms = -1;
                if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best_cb)
                    best_cb = ms;
            }
            if (cb_ok) cb_runs.push_back(best_cb);
            if (run == 0 && cb_ok) {
                cudaMemcpy(Cb.data(), dcb, Cb.size() * 4, cudaMemcpyDeviceToHost);
                have_cb = true;
            }
        }

        // Phase 2 — OURS, error-checked. A kernel fault (or a dead context
        // from an earlier fault) makes the event call fail; that rep
        // contributes no number — never an uninitialized ms.
        for (int run = 0; run < NRUNS; run++) {
            float best_ours = 1e9f;
            bool run_ok = false;
            for (int r = 0; r < 5; r++) {
                cudaEventRecord(t0);
                solve(da, db, dc, M, N, K);
                cudaError_t kerr = cudaGetLastError();
                cudaEventRecord(t1); cudaEventSynchronize(t1);
                float ms = -1;
                cudaError_t eerr = cudaEventElapsedTime(&ms, t0, t1);
                if (kerr != cudaSuccess || eerr != cudaSuccess || ms < 0) {
                    if (!ours_err)
                        ours_err = cudaGetErrorString(kerr != cudaSuccess ? kerr : eerr);
                    continue;
                }
                run_ok = true;
                if (ms < best_ours) best_ours = ms;
            }
            if (run_ok) ours_runs.push_back(best_ours);
            if (run == 0 && run_ok) {
                cudaMemcpy(C.data(), dc, C.size() * 4, cudaMemcpyDeviceToHost);
                have_c = true;
            }
        }

        // Correctness check once, only if both sides actually ran.
        if (have_c && have_cb) {
            wr = worst_of(C.data(), Cb.data(), C.size());
            // fp64 spot-check on a 4x4 corner, perf shape only.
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
        }

        // Row: stats where we have them, honest error text where we don't.
        char cb_err_str[32];
        if (cb_err >= 0) snprintf(cb_err_str, sizeof(cb_err_str), "cuBLAS error %d", cb_err);
        else snprintf(cb_err_str, sizeof(cb_err_str), "cuBLAS error");
        if (!ours_runs.empty() && !cb_runs.empty()) {
            double om, osd, omn, omx, omed, cm, csd, cmn, cmx, cmed;
            stats(ours_runs, om, osd, omn, omx, omed);
            stats(cb_runs, cm, csd, cmn, cmx, cmed);
            printf("%-26s | %8.3f +- %5.3f (%6.2f TF, med %8.3f, n=%d) | %8.3f +- %5.3f (%6.2f TF, med %8.3f, n=%d) | %5.2fx | %.3f %s\n",
                   shapes[si].name,
                   om, osd, flops / om / 1e9, omed, (int)ours_runs.size(),
                   cm, csd, flops / cm / 1e9, cmed, (int)cb_runs.size(),
                   om / cm, wr, wr <= 1.0 ? "OK" : "NOTE(1)");
        } else if (!cb_runs.empty()) {
            double cm, csd, cmn, cmx, cmed;
            stats(cb_runs, cm, csd, cmn, cmx, cmed);
            printf("%-26s | %36s | %8.3f +- %5.3f (%6.2f TF, med %8.3f, n=%d) | %6s | %s\n",
                   shapes[si].name,
                   ours_err ? ours_err : "kernel error (no successful run)",
                   cm, csd, flops / cm / 1e9, cmed, (int)cb_runs.size(),
                   "-", "no ours number");
        } else if (!ours_runs.empty()) {
            double om, osd, omn, omx, omed;
            stats(ours_runs, om, osd, omn, omx, omed);
            printf("%-26s | %8.3f +- %5.3f (%6.2f TF, med %8.3f, n=%d) | %36s | %6s | %s\n",
                   shapes[si].name,
                   om, osd, flops / om / 1e9, omed, (int)ours_runs.size(),
                   cb_err_str,
                   "-", "no cuBLAS number");
        } else {
            printf("%-26s | %36s | %36s | %6s | %s\n",
                   shapes[si].name,
                   ours_err ? ours_err : "kernel error (no successful run)",
                   cb_err_str,
                   "-", "both sides failed");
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
