#include "spec.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <random>
#include <string>

static std::vector<void*> g_allocs;

void cuda_free_all() {
    for (void* p : g_allocs) cudaFree(p);
    g_allocs.clear();
}

static void* register_alloc(void* p) {
    g_allocs.push_back(p);
    return p;
}

float* cuda_malloc_f(size_t n) {
    float* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) {
        fprintf(stderr, "cudaMalloc failed (%zu floats)\n", n);
        exit(1);
    }
    return (float*)register_alloc(p);
}

int* cuda_malloc_i(size_t n) {
    int* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(int)) != cudaSuccess) {
        fprintf(stderr, "cudaMalloc failed (%zu ints)\n", n);
        exit(1);
    }
    return (int*)register_alloc(p);
}

void cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    if (cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        fprintf(stderr, "cudaMemcpy H2D failed\n");
        exit(1);
    }
}

void cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    if (cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        fprintf(stderr, "cudaMemcpy D2H failed\n");
        exit(1);
    }
}

void cuda_sync() {
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error after sync: %s\n", cudaGetErrorString(e));
        exit(1);
    }
}

void fill_random_f(float* d_buf, size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> h(n);
    for (size_t i = 0; i < n; i++) h[i] = dist(rng);
    cuda_memcpy_h2d(d_buf, h.data(), n * sizeof(float));
}

static size_t worst_mismatch(const float* ha, const float* hb, size_t n,
                             float atol, float rtol, float& worst_err) {
    size_t worst = SIZE_MAX;
    worst_err = -1.0f;
    for (size_t i = 0; i < n; i++) {
        float diff = fabsf(ha[i] - hb[i]);
        float tol = atol + rtol * fabsf(hb[i]);
        float err = (tol > 0.0f) ? diff / tol : diff;
        if (!(diff <= tol) && err > worst_err) {
            worst_err = err;
            worst = i;
        }
    }
    return worst;
}

bool compare_f(const float* d_a, const float* d_b, size_t n, float atol, float rtol,
               std::string& detail) {
    std::vector<float> ha(n), hb(n);
    cuda_memcpy_d2h(ha.data(), d_a, n * sizeof(float));
    cuda_memcpy_d2h(hb.data(), d_b, n * sizeof(float));
    float worst_err;
    size_t w = worst_mismatch(ha.data(), hb.data(), n, atol, rtol, worst_err);
    if (w == SIZE_MAX) return true;
    char buf[256];
    snprintf(buf, sizeof(buf), "mismatch at [%zu]: got %g, want %g (err/tol = %g)",
             w, ha[w], hb[w], worst_err);
    detail = buf;
    return false;
}

// Copy device buffer to host std::vector<float>
void download_f(const float* d_buf, size_t n, std::vector<float>& out) {
    out.resize(n);
    cuda_memcpy_d2h(out.data(), d_buf, n * sizeof(float));
}

// Upload host vector to device buffer
void upload_f(float* d_buf, const std::vector<float>& h) {
    cuda_memcpy_h2d(d_buf, h.data(), h.size() * sizeof(float));
}

void upload_i(int* d_buf, const std::vector<int>& h) {
    cuda_memcpy_h2d(d_buf, h.data(), h.size() * sizeof(int));
}

bool compare_i(const int* d_a, const int* d_b, size_t n, std::string& detail) {
    std::vector<int> ha(n), hb(n);
    cuda_memcpy_d2h(ha.data(), d_a, n * sizeof(int));
    cuda_memcpy_d2h(hb.data(), d_b, n * sizeof(int));
    for (size_t i = 0; i < n; i++) {
        if (ha[i] != hb[i]) {
            char buf[256];
            snprintf(buf, sizeof(buf), "mismatch at [%zu]: got %d, want %d", i, ha[i], hb[i]);
            detail = buf;
            return false;
        }
    }
    return true;
}
