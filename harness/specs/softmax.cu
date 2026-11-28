// Spec: Softmax (medium)
// LeetGPU challenge 5: softmax over the whole vector (single row).
// output[i] = exp(x_i - max) / sum(exp(x_j - max)), tol 1e-5.
// Signature: solve(const float* input, float* output, int N)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <string>

extern "C" void solve(const float* input, float* output, int N);

static bool check(const std::vector<float>& h, float* out_d, int N, const char* tag) {
    double mx = h[0];
    for (int i = 1; i < N; i++) if (h[i] > mx) mx = h[i];
    std::vector<double> e(N);
    double s = 0.0;
    for (int i = 0; i < N; i++) { e[i] = exp(h[i] - mx); s += e[i]; }
    std::vector<float> ref(N);
    for (int i = 0; i < N; i++) ref[i] = (float)(e[i] / s);
    std::string detail;
    bool ok = compare_f(out_d, ref.data(), N, 1e-5f, 1e-5f, detail);
    if (!ok) fprintf(stderr, "softmax %s N=%d: %s\n", tag, N, detail.c_str());
    return ok;
}

static void set_vec(std::vector<float>& v, std::initializer_list<float> vals) {
    v.assign(vals);
}

extern "C" int run_spec() {
    // fixed cases
    {
        struct { const char* tag; std::vector<float> v; } fixed[] = {
            {"basic", {}}, {"zeros", {}}, {"negative", {}}, {"mixed", {}},
            {"tiny", {}}, {"large", {}}, {"single", {}},
        };
        set_vec(fixed[0].v, {1.0f, 2.0f, 3.0f});
        set_vec(fixed[1].v, {0.0f, 0.0f, 0.0f, 0.0f});
        set_vec(fixed[2].v, {-1.0f, -2.0f, -3.0f});
        set_vec(fixed[3].v, {1.0f, -2.0f, 3.0f, -4.0f});
        set_vec(fixed[4].v, {1e-6f, 1e-7f, 1e-8f, 1e-9f});
        set_vec(fixed[5].v, {10.0f, 15.0f, 20.0f});
        set_vec(fixed[6].v, {5.0f});
        for (auto& t : fixed) {
            int N = (int)t.v.size();
            float* in = cuda_malloc_f(N);
            float* out = cuda_malloc_f(N);
            upload_f(in, t.v);
            solve(in, out, N);
            cuda_sync();
            if (!check(t.v, out, N, t.tag)) return 1;
            cuda_free_all();
        }
    }
    // random cases
    const int Ns[] = {32, 100, 255, 1024, 500000};
    for (int N : Ns) {
        float* in = cuda_malloc_f(N);
        float* out = cuda_malloc_f(N);
        fill_random_f(in, N, -10.0f, 10.0f, (unsigned)N);
        std::vector<float> h;
        download_f(in, N, h);
        solve(in, out, N);
        cuda_sync();
        if (!check(h, out, N, "random")) return 1;
        cuda_free_all();
    }
    return 0;
}
