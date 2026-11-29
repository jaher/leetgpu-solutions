// GB10 benchmark: Q=21760 (every pyramid pixel), H=8, d=32, L=4, P=4,
// shapes [(128,128),(64,64),(32,32),(16,16)] — encoder self-attention.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>

extern "C" void solve(const float* value, const int* spatial_shapes, const float* sampling_loc,
                      const float* attn_weight, float* output, int num_queries, int num_heads,
                      int head_dim, int num_levels, int num_points);

int main() {
    int Q = 21760, H = 8, d = 32, L = 4, P = 4;
    std::vector<std::pair<int,int>> shapes = {{128,128},{64,64},{32,32},{16,16}};
    int total = 0;
    for (auto& [hh, ww] : shapes) total += hh * ww;
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<float> value((size_t)total * H * d);
    for (auto& x : value) x = nd(rng);
    std::vector<int> sh;
    for (auto& [hh, ww] : shapes) { sh.push_back(hh); sh.push_back(ww); }
    std::vector<float> loc((size_t)Q * H * L * P * 2), aw((size_t)Q * H * L * P);
    for (auto& x : loc) x = u01(rng);
    for (auto& x : aw) x = nd(rng);
    // softmax weights like the platform
    for (int q = 0; q < Q; q++)
        for (int h = 0; h < H; h++) {
            double mx = -1e300, sum = 0;
            for (int i = 0; i < L * P; i++) {
                double v = aw[((size_t)q * H + h) * L * P + i];
                if (v > mx) mx = v;
            }
            for (int i = 0; i < L * P; i++) {
                double v = aw[((size_t)q * H + h) * L * P + i];
                double e = exp(v - mx); aw[((size_t)q * H + h) * L * P + i] = (float)e; sum += e;
            }
            for (int i = 0; i < L * P; i++) aw[((size_t)q * H + h) * L * P + i] /= (float)sum;
        }
    std::vector<float> O((size_t)Q * H * d);
    float *d_v, *d_l, *d_a, *d_o; int* d_s;
    cudaMalloc(&d_v, value.size() * 4); cudaMalloc(&d_s, sh.size() * 4);
    cudaMalloc(&d_l, loc.size() * 4); cudaMalloc(&d_a, aw.size() * 4);
    cudaMalloc(&d_o, O.size() * 4);
    cudaMemcpy(d_v, value.data(), value.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, sh.data(), sh.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_l, loc.data(), loc.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, aw.data(), aw.size() * 4, cudaMemcpyHostToDevice);
    solve(d_v, d_s, d_l, d_a, d_o, Q, H, d, L, P);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_v, d_s, d_l, d_a, d_o, Q, H, d, L, P);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    // traffic: per (q,h): L·P·4 corner gathers × d floats (many out of range)
    double gbytes = ((double)Q * H * L * P * 4 * d * 4) / 1e9;
    printf("BEST: %.3f ms  (corner-gather traffic ~%.2f GB -> %.0f GB/s)\n",
           best, gbytes, gbytes / best * 1000.0);
    return 0;
}
