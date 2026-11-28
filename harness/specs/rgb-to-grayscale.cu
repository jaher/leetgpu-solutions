// Spec: RGB to Grayscale (easy)
// LeetGPU challenge 66: gray[i] = 0.299*R + 0.587*G + 0.114*B,
// input (height*width*3) float32, output (height*width).
// Signature: solve(const float* input, float* output, int width, int height)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* input, float* output, int width, int height);

extern "C" int run_spec() {
    struct Case { int w, h; };
    const Case cases[] = {{1, 1}, {2, 2}, {4, 4}, {16, 8}, {255, 129}, {640, 480}, {4096, 5120}};
    for (const Case& c : cases) {
        size_t nin = (size_t)c.w * c.h * 3, nout = (size_t)c.w * c.h;
        float* in = cuda_malloc_f(nin);
        float* out = cuda_malloc_f(nout);
        fill_random_f(in, nin, 0.0f, 255.0f, (unsigned)(c.w * 7 + c.h));

        solve(in, out, c.w, c.h);
        cuda_sync();

        std::vector<float> h, ref(nout);
        download_f(in, nin, h);
        for (int i = 0; i < c.w * c.h; i++) {
            size_t b = 3 * (size_t)i;
            ref[i] = 0.299f * h[b] + 0.587f * h[b + 1] + 0.114f * h[b + 2];
        }

        std::string detail;
        if (!compare_f(out, ref.data(), nout, 1e-4f, 1e-5f, detail)) {
            fprintf(stderr, "rgb-to-grayscale %dx%d: %s\n", c.w, c.h, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
