// Spec: Color Inversion (easy)
// LeetGPU challenge 7: invert RGB (255-x) of uint8 image (4 bytes/pixel), keep alpha.
// In-place. Signature: solve(unsigned char* image, int width, int height)
#include "../spec.h"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(unsigned char* image, int width, int height);

// helpers for byte buffers
static void fill_random_bytes(unsigned char* d, size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<unsigned char> h(n);
    for (size_t i = 0; i < n; i++) h[i] = (unsigned char)(rng() & 0xFF);
    cuda_memcpy_h2d(d, h.data(), n);
}

static bool compare_bytes(const unsigned char* d, const std::vector<unsigned char>& ref,
                          std::string& detail) {
    std::vector<unsigned char> got(ref.size());
    cuda_memcpy_d2h(got.data(), d, ref.size());
    for (size_t i = 0; i < ref.size(); i++) {
        if (got[i] != ref[i]) {
            char buf[256];
            snprintf(buf, sizeof(buf), "mismatch at [%zu]: got %u, want %u", i, got[i], ref[i]);
            detail = buf;
            return false;
        }
    }
    return true;
}

extern "C" int run_spec() {
    struct Case { int w, h; unsigned seed; };
    const Case cases[] = {
        {1, 1, 1}, {1, 2, 2}, {2, 2, 3}, {1, 3, 4}, {4, 4, 5}, {3, 5, 6},
        {64, 64, 7}, {64, 32, 8}, {257, 131, 9}, {4096, 5120, 10},
    };

    for (const Case& c : cases) {
        size_t n = (size_t)c.w * c.h * 4;
        unsigned char* img = (unsigned char*)cuda_malloc_f((n + 3) / 4);
        fill_random_bytes(img, n, c.seed);

        // reference on host: invert first 3 channels of each pixel
        std::vector<unsigned char> h(n);
        cuda_memcpy_d2h(h.data(), img, n);
        std::vector<unsigned char> ref = h;
        for (int i = 0; i < c.w * c.h; i++) {
            ref[i * 4 + 0] = 255 - ref[i * 4 + 0];
            ref[i * 4 + 1] = 255 - ref[i * 4 + 1];
            ref[i * 4 + 2] = 255 - ref[i * 4 + 2];
        }

        solve(img, c.w, c.h);
        cuda_sync();

        std::string detail;
        if (!compare_bytes(img, ref, detail)) {
            fprintf(stderr, "color-inversion %dx%d: %s\n", c.w, c.h, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
