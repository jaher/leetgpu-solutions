// Spec: Row-wise Argmax (medium)
// LeetGPU challenge 126: per-row argmax of a (B, V) fp32 matrix.
// Ties resolve to the SMALLEST column index. Output int32 (B,).
// Signature: solve(const float* logits, int* output, int B, int V)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>

extern "C" void solve(const float* logits, int* output, int B, int V);

static bool check(const std::vector<float>& h, const int* out_d, int B, int V, const char* tag) {
    std::vector<int> ref(B);
    for (int b = 0; b < B; b++) {
        float mx = h[(size_t)b * V];
        int arg = 0;
        for (int v = 1; v < V; v++)
            if (h[(size_t)b * V + v] > mx) { mx = h[(size_t)b * V + v]; arg = v; }
        ref[b] = arg;  // strict > keeps the FIRST (smallest) index on ties
    }
    std::vector<int> got(B);
    cuda_memcpy_d2h(got.data(), out_d, B * sizeof(int));
    for (int b = 0; b < B; b++) {
        if (got[b] != ref[b]) {
            fprintf(stderr, "row-argmax %s B=%d V=%d: row %d got %d want %d\n", tag, B, V, b,
                    got[b], ref[b]);
            return false;
        }
    }
    return true;
}

static bool run_case(int B, int V, unsigned seed, float lo = -10.0f, float hi = 10.0f) {
    size_t n = (size_t)B * V;
    float* d = cuda_malloc_f(n);
    int* out = cuda_malloc_i(B);
    fill_random_f(d, n, lo, hi, seed);
    std::vector<float> h;
    download_f(d, n, h);
    solve(d, out, B, V);
    cuda_sync();
    bool ok = check(h, out, B, V, "random");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    // example case
    {
        std::vector<float> logits = {1.0f, 3.0f, 2.0f, -1.0f, -2.0f, -0.5f, -0.5f, -3.0f};
        int B = 2, V = 4;
        float* d = cuda_malloc_f(logits.size());
        int* out = cuda_malloc_i(B);
        upload_f(d, logits);
        solve(d, out, B, V);
        cuda_sync();
        // row 0: argmax=1; row 1: max=-0.5 at cols 1 and 2 -> tie -> smallest = 1
        int got[2];
        cuda_memcpy_d2h(got, out, 2 * sizeof(int));
        if (got[0] != 1 || got[1] != 1) {
            fprintf(stderr, "row-argmax example: got %d,%d want 1,1\n", got[0], got[1]);
            return 1;
        }
        cuda_free_all();
    }
    if (!run_case(1, 1, 1)) return 1;                       // single element
    if (!run_case(3, 2, 2)) return 1;
    {
        // all zeros -> every row ties at 0 -> argmax 0
        int B = 4, V = 16;
        std::vector<float> h((size_t)B * V, 0.0f);
        float* d = cuda_malloc_f(h.size());
        int* out = cuda_malloc_i(B);
        upload_f(d, h);
        solve(d, out, B, V);
        cuda_sync();
        std::vector<int> got(B);
        cuda_memcpy_d2h(got.data(), out, B * sizeof(int));
        for (int b = 0; b < B; b++)
            if (got[b] != 0) { fprintf(stderr, "row-argmax zeros: got %d want 0\n", got[b]); return 1; }
        cuda_free_all();
    }
    if (!run_case(8, 100, 4, -100.0f, -1.0f)) return 1;     // all negative
    {
        // max in the LAST column
        int B = 16, V = 255;
        std::vector<float> h((size_t)B * V);
        for (size_t i = 0; i < h.size(); i++) h[i] = ((i * 2654435761u) % 2000) / 100.0f - 10.0f;
        for (int b = 0; b < B; b++) h[(size_t)b * V + V - 1] = 50.0f;
        float* d = cuda_malloc_f(h.size());
        int* out = cuda_malloc_i(B);
        upload_f(d, h);
        solve(d, out, B, V);
        cuda_sync();
        std::vector<int> got(B);
        cuda_memcpy_d2h(got.data(), out, B * sizeof(int));
        for (int b = 0; b < B; b++)
            if (got[b] != V - 1) { fprintf(stderr, "row-argmax last-col: got %d\n", got[b]); return 1; }
        cuda_free_all();
    }
    {
        // duplicated maxima -> tie -> smallest column
        int B = 32, V = 1000;
        std::vector<float> h((size_t)B * V);
        for (size_t i = 0; i < h.size(); i++) h[i] = ((i * 40503u) % 2000) / 100.0f - 10.0f;
        for (int b = 0; b < B; b++) { h[(size_t)b * V + 10] = 20.0f; h[(size_t)b * V + 900] = 20.0f; }
        float* d = cuda_malloc_f(h.size());
        int* out = cuda_malloc_i(B);
        upload_f(d, h);
        solve(d, out, B, V);
        cuda_sync();
        std::vector<int> got(B);
        cuda_memcpy_d2h(got.data(), out, B * sizeof(int));
        for (int b = 0; b < B; b++)
            if (got[b] != 10) { fprintf(stderr, "row-argmax tie: got %d want 10\n", got[b]); return 1; }
        cuda_free_all();
    }
    if (!run_case(64, 1024, 5)) return 1;
    if (!run_case(30, 32000, 6)) return 1;
    if (!run_case(128, 4096, 7, -1.0f, 1.0f)) return 1;
    return 0;
}
