#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <string>
#include <vector>

// Generic problem spec used by the shared driver in main.cu.
//
// A problem provides a spec .cu file that defines:
//   - spec_setup():   allocate + fill input/device buffers (both the candidate
//                     set and a pristine duplicate set for the reference run)
//   - spec_run_candidate(): launch the solution's solve() on the candidate set
//   - spec_run_reference(): launch the reference on the duplicate set
//   - spec_check():   compare candidate outputs against reference outputs
//   - spec_name/tolerance
//
// To keep the shared driver simple, each spec file instead implements a single
// extern "C" int run_spec() that does all of the above internally using the
// helpers below, returning 0 on pass, nonzero on fail. The driver just calls it
// and reports. This keeps per-problem boilerplate minimal while allowing
// arbitrary signatures.

struct SpecResult {
    bool pass = false;
    std::string detail;
};

// Helpers available to spec files.
float* cuda_malloc_f(size_t n);            // float buffer, unchecked abort on fail
int* cuda_malloc_i(size_t n);              // int32 buffer
void cuda_memcpy_h2d(void* dst, const void* src, size_t bytes);
void cuda_memcpy_d2h(void* dst, const void* src, size_t bytes);
void cuda_sync();
void cuda_free_all();                      // frees everything registered so far

// Fill a float device buffer with uniform values in [lo, hi) using a
// host-side RNG (deterministic seed per call).
void fill_random_f(float* d_buf, size_t n, float lo, float hi, unsigned seed);

// Compare two float device buffers with atol/rtol; on mismatch, fills `detail`
// with the index and values of the worst element. Returns true if equal.
bool compare_f(const float* d_a, const float* h_ref, size_t n, float atol, float rtol,
               std::string& detail);
bool compare_i(const int* d_a, const int* d_b, size_t n, std::string& detail);

// Host<->device vector helpers
void download_f(const float* d_buf, size_t n, std::vector<float>& out);
void download_i(const int* d_buf, size_t n, std::vector<int>& out);
void upload_f(float* d_buf, const std::vector<float>& h);
void upload_i(int* d_buf, const std::vector<int>& h);

extern "C" int run_spec();  // implemented by each spec file

// fp16 handling: device buffers are uint16 raw; convert host-side.
// (fp16 hardware conversion kernels would be overkill for the harness)
unsigned short* cuda_malloc_h(size_t n);   // half buffer (raw u16)
void fill_random_h(unsigned short* d_buf, size_t n, float lo, float hi, unsigned seed);
void download_h(const unsigned short* d_buf, size_t n, std::vector<float>& out);  // half->f32
void upload_h(unsigned short* d_buf, const std::vector<float>& h);                // f32->half
bool compare_h(const unsigned short* d_a, const float* h_ref, size_t n, float atol, float rtol,
               std::string& detail);
