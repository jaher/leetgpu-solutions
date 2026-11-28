// Spec: Rainbow Table (easy)
// LeetGPU challenge 24: apply FNV-1a (32-bit, wraparound) R times per element.
// input int32, output uint32; exact match required (atol=rtol=0).
// Signature: solve(const int* input, unsigned int* output, int N, int R)
#include "../spec.h"
#include <cstdio>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const int* input, unsigned int* output, int N, int R);

static uint32_t fnv1a_ref(uint32_t x) {
    const uint32_t prime = 16777619u, basis = 2166136261u;
    uint32_t h = basis;
    for (int b = 0; b < 4; b++) {
        uint32_t byte = (x >> (b * 8)) & 0xFFu;
        h = (h ^ byte) * prime;
    }
    return h;
}

extern "C" int run_spec() {
    struct Case { int N, R; };
    const Case cases[] = {{1, 1}, {4, 3}, {100, 10}, {255, 1}, {1024, 5}, {10000, 20}, {5000000, 10}};

    std::mt19937 rng(42);
    std::uniform_int_distribution<int64_t> dist(0, 2147483647);

    for (const Case& c : cases) {
        int N = c.N, R = c.R;
        std::vector<int> h(N);
        for (int i = 0; i < N; i++) h[i] = (int)dist(rng);

        int* din = (int*)cuda_malloc_i(N);
        unsigned int* dout = (unsigned int*)cuda_malloc_i(N);
        cuda_memcpy_h2d(din, h.data(), N * sizeof(int));

        solve(din, dout, N, R);
        cuda_sync();

        std::vector<uint32_t> ref(N);
        for (int i = 0; i < N; i++) {
            uint32_t v = (uint32_t)h[i];
            for (int r = 0; r < R; r++) v = fnv1a_ref(v);
            ref[i] = v;
        }

        std::vector<uint32_t> got(N);
        cuda_memcpy_d2h(got.data(), dout, N * sizeof(uint32_t));
        for (int i = 0; i < N; i++) {
            if (got[i] != ref[i]) {
                char buf[256];
                snprintf(buf, sizeof(buf), "mismatch at [%d]: got %u, want %u", i, got[i], ref[i]);
                fprintf(stderr, "rainbow-table N=%d R=%d: %s\n", N, R, buf);
                return 1;
            }
        }
        cuda_free_all();
    }
    return 0;
}
