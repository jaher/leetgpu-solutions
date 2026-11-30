// GB10 benchmark: batch=8, heads=32, D=128, block_size=16, ctx=2048 (perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* Q, const float* K_cache, const float* V_cache,
                      const int* block_table, const int* context_lens, float* output,
                      int batch, int heads, int D, int block_size, int max_ctx);
int main() {
    int batch = 8, heads = 32, D = 128, bs = 16, ctx = 2048;
    int nblocks = batch * ctx / bs + 8;
    size_t nq = (size_t)batch * heads * D;
    size_t nc = (size_t)nblocks * bs * heads * D;
    std::vector<float> Q(nq), Kc(nc), Vc(nc);
    std::vector<int> bt((size_t)batch * (ctx / bs)), cl(batch);
    srand(4);
    for (auto& x : Q) x = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& x : Kc) x = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& x : Vc) x = (rand() % 2001 - 1000) / 1000.0f;
    // scattered block assignment
    std::vector<int> perm(nblocks);
    for (int i = 0; i < nblocks; i++) perm[i] = i;
    for (int i = nblocks - 1; i > 0; i--) std::swap(perm[i], perm[rand() % (i + 1)]);
    int nxt = 0;
    for (int b = 0; b < batch; b++) {
        cl[b] = ctx;
        for (int j = 0; j < ctx / bs; j++) bt[(size_t)b * (ctx/bs) + j] = perm[nxt++];
    }
    float *d_q, *d_k, *d_v, *d_o;
    int *d_bt, *d_cl;
    cudaMalloc(&d_q, nq*4); cudaMalloc(&d_k, nc*4); cudaMalloc(&d_v, nc*4);
    cudaMalloc(&d_o, nq*4); cudaMalloc(&d_bt, bt.size()*4); cudaMalloc(&d_cl, batch*4);
    cudaMemcpy(d_q, Q.data(), nq*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, Kc.data(), nc*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, Vc.data(), nc*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bt, bt.data(), bt.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cl, cl.data(), batch*4, cudaMemcpyHostToDevice);
    solve(d_q, d_k, d_v, d_bt, d_cl, d_o, batch, heads, D, bs, ctx / bs);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_q, d_k, d_v, d_bt, d_cl, d_o, batch, heads, D, bs, ctx / bs);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
    }
    double flops = 2.0 * batch * heads * ctx * D * 2;
    printf("BEST: %.3f ms (%.1f GFLOP, %.2f TFLOPS)\n", best, flops/1e9, flops/best/1e9);
    return 0;
}
