// GB10 benchmark: color inversion at the perf shape 4096x5120 (20.9 MB,
// in-place). Includes a ragged shape (npix % 4 != 0) for the bulk+tail
// path (T59).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(unsigned char* image, int width, int height);
int main() {
    struct C {
        int w, h;
    };
    for (C c : {C{4096, 5120}, C{1023, 1023}}) {
        long long npix = (long long)c.w * c.h;
        size_t n = (size_t)npix * 4;
        std::mt19937 rng(9);
        std::vector<unsigned char> h(n);
        for (auto& v : h) v = (unsigned char)(rng() & 0xFF);
        unsigned char* d_img;
        cudaMalloc(&d_img, n);
        cudaMemcpy(d_img, h.data(), n, cudaMemcpyHostToDevice);
        solve(d_img, c.w, c.h);
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        float best = 1e9f;
        for (int r = 0; r < 50; r++) {
            cudaEventRecord(t0);
            solve(d_img, c.w, c.h);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms;
            cudaEventElapsedTime(&ms, t0, t1);
            if (ms < best) best = ms;
        }
        std::vector<unsigned char> got(n);
        cudaMemcpy(got.data(), d_img, n, cudaMemcpyDeviceToHost);
        // 51 inversions ran (1 + 50 timed) = odd => final = 255 - x for RGB
        // bytes; alpha bytes (i % 4 == 3) are never touched
        double worst = 0;
        for (size_t i = 0; i < n; i += 9991) {
            if (i % 4 == 3) continue;
            double e = fabs((double)got[i] - (255 - h[i]));
            if (e > worst) worst = e;
        }
        double gb = (double)n * 2 / 1e9;
        printf("%dx%d (%lld px): %.4f ms (%.0f GB/s), double-invert spot-worst err %g\n", c.w,
               c.h, npix, best, gb / (best / 1e3), worst);
        cudaFree(d_img);
    }
    return 0;
}
