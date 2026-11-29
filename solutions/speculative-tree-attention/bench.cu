// GB10 benchmark: P=8192, T=64, H=32, D=128 (platform perf shape).
// Context KV = 8192·32·128·4·2 = 268 MB streamed once per 8-node block group.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>

extern "C" void solve(const float* Q, const float* K_cache, const float* V_cache,
                      const float* K_tree, const float* V_tree, const int* parents, float* output,
                      int P, int T, int H, int D);

int main() {
    int P = 8192, T = 64, H = 32, D = 128;
    std::mt19937 rng(132);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    size_t cn = (size_t)P * H * D, tn_ = (size_t)T * H * D;
    std::vector<float> Q(tn_), Kc(cn), Vc(cn), Kt(tn_), Vt(tn_), O(tn_);
    for (auto& x : Q) x = ud(rng);
    for (auto& x : Kc) x = ud(rng);
    for (auto& x : Vc) x = ud(rng);
    for (auto& x : Kt) x = ud(rng);
    for (auto& x : Vt) x = ud(rng);
    std::vector<int> par = {-1};
    for (int i = 1; i < T; i++) par.push_back((int)(rng() % (i + 1)) - 1);
    float *d_q, *d_kc, *d_vc, *d_kt, *d_vt, *d_o; int* d_par;
    cudaMalloc(&d_q, tn_ * 4); cudaMalloc(&d_kc, cn * 4); cudaMalloc(&d_vc, cn * 4);
    cudaMalloc(&d_kt, tn_ * 4); cudaMalloc(&d_vt, tn_ * 4); cudaMalloc(&d_o, tn_ * 4);
    cudaMalloc(&d_par, T * 4);
    cudaMemcpy(d_q, Q.data(), tn_ * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kc, Kc.data(), cn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vc, Vc.data(), cn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kt, Kt.data(), tn_ * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vt, Vt.data(), tn_ * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_par, par.data(), T * 4, cudaMemcpyHostToDevice);
    solve(d_q, d_kc, d_vc, d_kt, d_vt, d_par, d_o, P, T, H, D);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_q, d_kc, d_vc, d_kt, d_vt, d_par, d_o, P, T, H, D);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gflop = 2.0 * T * H * (P + T) * (double)D / 1e9;
    double gbytes = (double)(2 * cn + 3 * tn_) * 4 / 1e9;
    printf("BEST: %.3f ms  (%.1f GFLOP -> %.2f TFLOPS; %.2f GB -> %.0f GB/s)\n",
           best, gflop, gflop / best, gbytes, gbytes / best * 1000.0);
    return 0;
}
