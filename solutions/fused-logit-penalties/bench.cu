// GB10 benchmark: B=256, V=128256, P=1024, G=512 (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* logits, const int* prompt_tokens, const int* output_tokens,
                      const float* presence_penalty, const float* frequency_penalty,
                      const float* repetition_penalty, float* output, int B, int V, int P, int G);
int main() {
    int B = 256, V = 128256, P = 1024, G = 512;
    std::vector<float> logits((size_t)B * V), pres(B), freq(B), rep(B);
    std::vector<int> prompt((size_t)B * P), gen((size_t)B * G);
    srand(11);
    for (auto& x : logits) x = (float)((rand() % 10000) - 5000) / 100.0f;
    for (int b = 0; b < B; b++) { pres[b] = (rand() % 200) / 100.0f; freq[b] = (rand() % 200) / 100.0f; rep[b] = 0.5f + (rand() % 150) / 100.0f; }
    for (auto& t : prompt) t = (t = rand() % V, t);
    for (auto& t : gen) t = rand() % V;
    float* d_logits; cudaMalloc(&d_logits, (size_t)B * V * 4);
    float* d_out; cudaMalloc(&d_out, (size_t)B * V * 4);
    int* d_prompt; cudaMalloc(&d_prompt, (size_t)B * P * 4);
    int* d_gen; cudaMalloc(&d_gen, (size_t)B * G * 4);
    float* d_pres; cudaMalloc(&d_pres, B * 4);
    float* d_freq; cudaMalloc(&d_freq, B * 4);
    float* d_rep; cudaMalloc(&d_rep, B * 4);
    cudaMemcpy(d_logits, logits.data(), (size_t)B * V * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_prompt, prompt.data(), (size_t)B * P * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gen, gen.data(), (size_t)B * G * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pres, pres.data(), B * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_freq, freq.data(), B * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rep, rep.data(), B * 4, cudaMemcpyHostToDevice);
    // warmup
    solve(d_logits, d_prompt, d_gen, d_pres, d_freq, d_rep, d_out, B, V, P, G);
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_logits, d_prompt, d_gen, d_pres, d_freq, d_rep, d_out, B, V, P, G);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double mb = (double)B * V * 4 * 2 / 1e6;   // logits read + output write
    printf("BEST: %.3f ms  (apply stream %.0f MB -> %.0f GB/s; scratch memset+atomics extra)\n",
           best, mb, mb / (best / 1000.0) / 1000.0);
    return 0;
}
