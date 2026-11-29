// Shared helpers for the edge-case test suite (tests/). These complement
// the harness specs: each edge spec defines run_spec() returning 0 on
// pass, and may reuse harness/util.cu helpers plus these.
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// report helper: prints and returns false on first failure
inline bool edge_check(bool cond, const std::string& what, std::string& detail) {
    if (!cond) {
        detail = what;
        fprintf(stderr, "    EDGE FAIL: %s\n", what.c_str());
        return false;
    }
    return true;
}

// bit-exact float comparison (for cases where the reference IS the same
// arithmetic; e.g. checking an identity transform)
inline bool bits_equal_f(const float* got, const float* want, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned g, w;
        std::memcpy(&g, &got[i], 4);
        std::memcpy(&w, &want[i], 4);
        if (g != w) {
            // treat 0.0f == -0.0f as equal
            if ((g & 0x7fffffffu) == 0 && (w & 0x7fffffffu) == 0) continue;
            return false;
        }
    }
    return true;
}

// all-close with atol/rtol (mirrors harness compare_f but host-only)
inline bool allclose_f(const std::vector<float>& got, const std::vector<float>& want, float atol,
                       float rtol, std::string& detail) {
    if (got.size() != want.size()) {
        detail = "size mismatch";
        return false;
    }
    for (size_t i = 0; i < got.size(); i++) {
        float tol = atol + rtol * std::fabs(want[i]);
        if (std::isnan(got[i]) && std::isnan(want[i])) continue;
        if (std::fabs(got[i] - want[i]) > tol) {
            char buf[256];
            snprintf(buf, sizeof(buf), "idx %zu: got %g want %g", i, got[i], want[i]);
            detail = buf;
            return false;
        }
    }
    return true;
}
