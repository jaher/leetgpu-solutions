// GB10 benchmark: T=4096, H=1024, I=1408, E=16, K=2 (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* x, const int* topk_ids, const float* topk_weights,
                      const float* w_gate, const float* w_up, const float* w_down, float* output,
                      int T, int H, int I, int E, int K);
int main() {
    int T = 4096, H = 1024, I = 1408, E = 16, K = 2;
    std::vector<float> x((size_t)T * H), ws((size_t)T * K), out((size_t)T * H);
    std::vector<int> ids((size_t)T * K);
    srand(47);
    for (auto& v : x) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : ws) v = (rand() % 2001 - 1000) / 1000.0f;
    for (int t = 0; t < T; t++) { ids[(size_t)t * K] = t % E; ids[(size_t)t * K + 1] = (t + 7) % E; }
    std::vector<float> wg((size_t)E * H * I), wu((size_t)E * H * I), wdown((size_t)E * I * H);
    for (auto& v : wg) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : wu) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : wdown) v = (rand() % 2001 - 1000) / 1000.0f;
    float *d_x, *d_ws, *d_wg, *d_wu, *d_wd, *d_out;
    int* d_ids;
    cudaMalloc(&d_x, x.size()*4); cudaMalloc(&d_ws, ws.size()*4);
    cudaMalloc(&d_ids, ids.size()*4);
    cudaMalloc(&d_wg, wg.size()*4); cudaMalloc(&d_wu, wu.size()*4); cudaMalloc(&d_wd, wdown.size()*4);
    cudaMalloc(&d_out, out.size()*4);
    cudaMemcpy(d_x, x.data(), x.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ws, ws.data(), ws.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, ids.data(), ids.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wg, wg.data(), wg.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wu, wu.data(), wu.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wd, wdown.data(), wdown.size()*4, cudaMemcpyHostToDevice);
    solve(d_x, d_ids, d_ws, d_wg, d_wu, d_wd, d_out, T, H, I, E, K);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_x, d_ids, d_ws, d_wg, d_wu, d_wd, d_out, T, H, I, E, K);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gf = 3.0 * 2.0 * T * K * (double)H * I / 1e9;
    printf("BEST: %.3f ms  (%.1f GFLOP -> %.2f TFLOPS; weights 275MB streamed once per expert)\n",
           best, gf, gf / (best / 1000.0) / 1000.0);
    return 0;
}
