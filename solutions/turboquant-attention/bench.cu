// GB10 benchmark: B=32, S=32768, D=128, C=16 (platform perf shape).
// Output 4M floats; K-side inputs 4M uint8 + 4M int8 + 128K gamma.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

extern "C" void solve(const float* Q, const unsigned char* K_idx, const signed char* qjl_signs,
                      const float* gamma, const float* Pi, const float* S_mat,
                      const float* codebook, float* scores, int B, int S, int D, int C);

int main() {
    int B = 32, S = 32768, D = 128, C = 16;
    std::mt19937 rng(95);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // random rotation via Gram-Schmidt on CPU
    std::vector<float> Pi((size_t)D * D);
    {
        std::vector<double> G((size_t)D * D);
        for (auto& v : G) v = nd(rng);
        for (int j = 0; j < D; j++) {
            std::vector<double> col(D);
            for (int i = 0; i < D; i++) col[i] = G[(size_t)i * D + j];
            for (int k = 0; k < j; k++) {
                double dot = 0;
                for (int i = 0; i < D; i++) dot += col[i] * Pi[(size_t)i * D + k];
                for (int i = 0; i < D; i++) col[i] -= dot * Pi[(size_t)i * D + k];
            }
            double nrm = 0;
            for (int i = 0; i < D; i++) nrm += col[i] * col[i];
            nrm = sqrt(nrm);
            for (int i = 0; i < D; i++) Pi[(size_t)i * D + j] = (float)(col[i] / nrm);
        }
    }
    std::vector<float> S_mat((size_t)D * D);
    for (auto& v : S_mat) v = nd(rng);
    std::vector<float> cb(C);
    for (int i = 0; i < C; i++) cb[i] = -1.0f + 2.0f * i / (C - 1);
    std::vector<float> Q((size_t)B * D);
    for (auto& v : Q) v = 0.5f * nd(rng);
    std::vector<uint8_t> K_idx((size_t)S * D);
    std::vector<int8_t> signs((size_t)S * D);
    std::vector<float> gamma(S);
    // plausible encoded payloads: indices uniform over C, signs ±1, gamma realistic
    for (auto& b : K_idx) b = (uint8_t)(rng() % C);
    for (auto& b : signs) b = (rng() % 2) ? 1 : -1;
    for (auto& g : gamma) g = 0.05f * (float)fabs(nd(rng));
    float* d_q; unsigned char* d_ki; signed char* d_sg; float* d_g, *d_pi, *d_sm, *d_cb, *d_o;
    cudaMalloc(&d_q, Q.size() * 4); cudaMalloc(&d_ki, K_idx.size());
    cudaMalloc(&d_sg, signs.size()); cudaMalloc(&d_g, gamma.size() * 4);
    cudaMalloc(&d_pi, Pi.size() * 4); cudaMalloc(&d_sm, S_mat.size() * 4);
    cudaMalloc(&d_cb, C * 4); cudaMalloc(&d_o, (size_t)B * S * 4);
    cudaMemcpy(d_q, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ki, K_idx.data(), K_idx.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sg, signs.data(), signs.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, gamma.data(), gamma.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pi, Pi.data(), Pi.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sm, S_mat.data(), S_mat.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cb, cb.data(), C * 4, cudaMemcpyHostToDevice);
    solve(d_q, d_ki, d_sg, d_g, d_pi, d_sm, d_cb, d_o, B, S, D, C);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_q, d_ki, d_sg, d_g, d_pi, d_sm, d_cb, d_o, B, S, D, C);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gflop = 2.0 * B * S * D / 1e9;
    double gbytes = ((double)S * D * 2 + S * 4 + (size_t)B * S * 4) / 1e9;
    printf("BEST: %.3f ms  (%.2f GFLOP -> %.2f TFLOPS; %.2f GB -> %.0f GB/s)\n",
           best, gflop, gflop / best, gbytes, gbytes / best * 1000.0);
    return 0;
}
