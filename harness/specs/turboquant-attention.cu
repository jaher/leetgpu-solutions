// Spec: TurboQuant KV Cache Attention (hard)
// LeetGPU challenge 95: scores[b,s] = Q_b · K̃_s with
//   K̃_s = codebook[K_idx[s,:]]·Pi + (√(π/2)/D)·γ_s·(signs[s,:]·S_mat)
// Row convention: K̃_mse = K_centroids @ Pi (row vector times matrix).
// Reference: CPU double over all outputs (B·S ≤ 32·32768 = 1M cells, D ≤ 256 —
// sampled cells for the big cases). Tolerance 1e-3 + 1e-3 rel (platform atol/rtol).
// Encoder (mirrors challenge.py): random orthogonal Pi (Gram-Schmidt QR),
// K rotated, scalar-quantized to nearest centroid, residual r = K − K̃_mse,
// γ = ||r||, signs = sign(r @ S_mat^T) with 0 mapped to +1.
// Perf: B=32, S=32768, D=128, C=16.
// Signature: solve(Q, K_idx, qjl_signs, gamma, Pi, S_mat, codebook, scores, B, S, D, C)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <cstring>

extern "C" void solve(const float* Q, const unsigned char* K_idx, const signed char* qjl_signs,
                      const float* gamma, const float* Pi, const float* S_mat,
                      const float* codebook, float* scores, int B, int S, int D, int C);

// Gram-Schmidt orthonormalization of a random DxD matrix (row-major)
static void make_rotation(std::vector<float>& Pi, int D, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<double> G((size_t)D * D);
    for (auto& v : G) v = nd(rng);
    Pi.assign((size_t)D * D, 0.0f);
    for (int j = 0; j < D; j++) {                    // orthonormalize column j
        std::vector<double> col(D);
        for (int i = 0; i < D; i++) col[i] = G[(size_t)i * D + j];
        for (int k = 0; k < j; k++) {
            double dot = 0;
            for (int i = 0; i < D; i++) dot += col[i] * Pi[(size_t)i * D + k];
            for (int i = 0; i < D; i++) col[i] -= dot * Pi[(size_t)i * D + k];
        }
        double nrm = 0;
        for (int i = 0; i < D; i++) nrm += col[i] * col[i];
        nrm = sqrt(nrm);
        for (int i = 0; i < D; i++) Pi[(size_t)i * D + j] = (float)(col[i] / nrm);
    }
}

// encode keys the TurboQuant way; fills K_idx, signs, gamma
static void encode_keys(const std::vector<float>& K, const std::vector<float>& Pi,
                        const std::vector<float>& S_mat, const std::vector<float>& codebook,
                        std::vector<uint8_t>& K_idx, std::vector<int8_t>& signs,
                        std::vector<float>& gamma, int S, int D, int C, std::mt19937& rng) {
    std::uniform_real_distribution<float> jitter(0.0f, 1e-7f);
    K_idx.assign((size_t)S * D, 0);
    signs.assign((size_t)S * D, 1);
    gamma.assign(S, 0.0f);
    for (int s = 0; s < S; s++) {
        // y = K @ Pi.T  (row convention: y_d = Σ_i K_i * Pi[d,i]... challenge: Y = K @ Pi.T
        // means y[d] = Σ_i K[s,i] * Pi.T[i,d] = Σ_i K[s,i] * Pi[d,i])
        double y[256];
        for (int d = 0; d < D; d++) {
            double acc = 0;
            for (int i = 0; i < D; i++) acc += (double)K[(size_t)s * D + i] * Pi[(size_t)d * D + i];
            y[d] = acc;
        }
        // quantize each y[d] to nearest centroid (ties: argmin picks first — use < and jitter)
        double mse_row[256];
        for (int d = 0; d < D; d++) {
            int best = 0; double bd = 1e30;
            for (int c = 0; c < C; c++) {
                double df = fabs(y[d] - codebook[c]) + jitter(rng);
                if (df < bd) { bd = df; best = c; }
            }
            K_idx[(size_t)s * D + d] = (uint8_t)best;
            mse_row[d] = codebook[best];
        }
        // K_mse row = mse_row @ Pi  (K_mse[d] = Σ_i mse_row[i] * Pi[i,d])
        double kmse[256];
        for (int d = 0; d < D; d++) {
            double acc = 0;
            for (int i = 0; i < D; i++) acc += mse_row[i] * Pi[(size_t)i * D + d];
            kmse[d] = acc;
        }
        // residual r = K - K_mse; gamma = ||r||; proj = r @ S_mat.T (proj[d] = Σ_i r[i]*S_mat[d,i])
        double nrm = 0;
        for (int d = 0; d < D; d++) {
            double r = (double)K[(size_t)s * D + d] - kmse[d];
            nrm += r * r;
        }
        gamma[s] = (float)sqrt(nrm);
        for (int d = 0; d < D; d++) {
            double acc = 0;
            for (int i = 0; i < D; i++)
                acc += ((double)K[(size_t)s * D + i] - kmse[i]) * S_mat[(size_t)d * D + i];
            int8_t sg = (acc > 0) ? 1 : (acc < 0 ? -1 : 1);
            signs[(size_t)s * D + d] = sg;
        }
    }
}

static bool run_case(const std::vector<float>& Q, const std::vector<uint8_t>& K_idx,
                     const std::vector<int8_t>& signs, const std::vector<float>& gamma,
                     const std::vector<float>& Pi, const std::vector<float>& S_mat,
                     const std::vector<float>& codebook, int B, int S, int D, int C,
                     bool full, const char* tag) {
    size_t qn = (size_t)B * D, sn = (size_t)S * D, pn = (size_t)D * D;
    size_t on = (size_t)B * S;
    int* d_q = cuda_malloc_i(qn); int* d_ki = cuda_malloc_i(sn);
    int* d_sg = cuda_malloc_i(sn);
    int* d_g = (int*)cuda_malloc_f(S);
    int* d_pi = (int*)cuda_malloc_f(pn);
    int* d_sm = (int*)cuda_malloc_f(pn);
    int* d_cb = (int*)cuda_malloc_f(C);
    int* d_o = (int*)cuda_malloc_f(on);
    std::vector<float> g(on, 777.0f);
    cuda_memcpy_h2d(d_o, g.data(), on * 4);
    cuda_memcpy_h2d(d_q, Q.data(), qn * 4);
    cuda_memcpy_h2d(d_ki, K_idx.data(), sn);
    cuda_memcpy_h2d(d_sg, signs.data(), sn);
    cuda_memcpy_h2d(d_g, gamma.data(), S * 4);
    cuda_memcpy_h2d(d_pi, Pi.data(), pn * 4);
    cuda_memcpy_h2d(d_sm, S_mat.data(), pn * 4);
    cuda_memcpy_h2d(d_cb, codebook.data(), C * 4);
    solve((float*)d_q, (unsigned char*)d_ki, (signed char*)d_sg, (float*)d_g,
          (float*)d_pi, (float*)d_sm, (float*)d_cb, (float*)d_o, B, S, D, C);
    cuda_sync();
    // double reference
    const double TQ_SCALE = sqrt(M_PI / 2.0) / D;
    std::vector<float> got(on);
    cuda_memcpy_d2h(got.data(), d_o, on * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    // cells to check: all if full, else 4096 spread deterministically
    std::vector<size_t> cells;
    if (full) {
        cells.resize(on);
        for (size_t i = 0; i < on; i++) cells[i] = i;
    } else {
        for (int i = 0; i < 4096; i++) cells.push_back((size_t)i * on / 4096);
    }
    for (size_t cell : cells) {
        int b = (int)(cell / S), s = (int)(cell % S);
        double acc = 0;
        for (int d = 0; d < D; d++) {
            double qpi = 0, qs = 0;
            for (int k = 0; k < D; k++) {
                double q = Q[(size_t)b * D + k];
                qpi += q * Pi[(size_t)k * D + d];
                qs += q * S_mat[(size_t)k * D + d];
            }
            acc += (double)codebook[K_idx[(size_t)s * D + d]] * qpi
                 + TQ_SCALE * (double)gamma[s] * signs[(size_t)s * D + d] * qs;
        }
        float df = fabsf(got[cell] - (float)acc);
        if (df > 1e-3f + 1e-3f * (float)fabs(acc)) {
            if (first == SIZE_MAX) first = cell;
            bad++; if (df > worst) worst = df;
        }
    }
    bool ok = bad == 0;
    printf("%-12s B=%d S=%d D=%d C=%d (%zu cells): %s", tag, B, S, D, C, cells.size(),
           ok ? "ok" : "FAIL");
    if (!ok) {
        size_t fi = (first == SIZE_MAX) ? 0 : first;
        printf(" (bad=%d first=[%zu,%zu] got %g worst %g)", bad, fi / S, fi % S,
               first == SIZE_MAX ? 0.f : got[fi], worst);
    }
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(95);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto make_cb = [&](int C) {
        std::vector<float> cb(C);
        for (int i = 0; i < C; i++) cb[i] = -1.0f + 2.0f * i / (C - 1);
        return cb;
    };
    // statement example: Pi=I, S_mat=I, gamma=0, signs=+1, hand-checked output
    {
        int B = 2, S = 3, D = 2, C = 4;
        std::vector<float> Q = {1,0, 0,1};
        std::vector<uint8_t> K_idx = {0,3, 1,2, 3,0};
        std::vector<int8_t> signs(S * D, 1);
        std::vector<float> gamma(S, 0.0f);
        std::vector<float> Pi = {1,0, 0,1};
        std::vector<float> S_mat = {1,0, 0,1};
        std::vector<float> cb = {-0.75f, -0.25f, 0.25f, 0.75f};
        int* d_q = cuda_malloc_i(4); int* d_ki = cuda_malloc_i(6);
        int* d_sg = cuda_malloc_i(6);
        int* d_g = (int*)cuda_malloc_f(3);
        int* d_pi = (int*)cuda_malloc_f(4); int* d_sm = (int*)cuda_malloc_f(4);
        int* d_cb = (int*)cuda_malloc_f(4); int* d_o = (int*)cuda_malloc_f(6);
        std::vector<float> g(6, 777.0f);
        cuda_memcpy_h2d(d_o, g.data(), 24);
        cuda_memcpy_h2d(d_q, Q.data(), 16); cuda_memcpy_h2d(d_ki, K_idx.data(), 6);
        cuda_memcpy_h2d(d_sg, signs.data(), 6); cuda_memcpy_h2d(d_g, gamma.data(), 12);
        cuda_memcpy_h2d(d_pi, Pi.data(), 16); cuda_memcpy_h2d(d_sm, S_mat.data(), 16);
        cuda_memcpy_h2d(d_cb, cb.data(), 16);
        solve((float*)d_q, (unsigned char*)d_ki, (signed char*)d_sg, (float*)d_g,
              (float*)d_pi, (float*)d_sm, (float*)d_cb, (float*)d_o, B, S, D, C);
        cuda_sync();
        std::vector<float> got(6);
        cuda_memcpy_d2h(got.data(), d_o, 24);
        float want[6] = {-0.75f, -0.25f, 0.75f, 0.75f, 0.25f, -0.75f};
        bool ok = true;
        for (int i = 0; i < 6; i++)
            if (fabsf(got[i] - want[i]) > 1e-4f) {
                printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false;
            }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // 1x1 D=1 (edge), zero query, small
    {
        int B = 1, S = 1, D = 1, C = 2;
        std::vector<float> Pi, S_mat;
        make_rotation(Pi, D, rng);
        S_mat.assign(1, nd(rng));
        std::vector<float> cb = make_cb(C);
        std::vector<float> Q(B * D);
        for (auto& v : Q) v = 0.5f * nd(rng);
        std::vector<float> K((size_t)S * D);
        for (auto& v : K) v = 0.3f * nd(rng);
        std::vector<uint8_t> ki; std::vector<int8_t> sg; std::vector<float> gm;
        encode_keys(K, Pi, S_mat, cb, ki, sg, gm, S, D, C, rng);
        if (!run_case(Q, ki, sg, gm, Pi, S_mat, cb, B, S, D, C, true, "1x1-D1")) return 1;
    }
    {
        int B = 2, S = 3, D = 4, C = 4;
        std::vector<float> Pi, S_mat;
        make_rotation(Pi, D, rng);
        S_mat.resize((size_t)D * D);
        for (auto& v : S_mat) v = nd(rng);
        std::vector<float> cb = make_cb(C);
        std::vector<float> Q((size_t)B * D, 0.0f);
        std::vector<float> K((size_t)S * D);
        for (auto& v : K) v = 0.3f * nd(rng);
        std::vector<uint8_t> ki; std::vector<int8_t> sg; std::vector<float> gm;
        encode_keys(K, Pi, S_mat, cb, ki, sg, gm, S, D, C, rng);
        if (!run_case(Q, ki, sg, gm, Pi, S_mat, cb, B, S, D, C, true, "zero-q")) return 1;
    }
    // power-of-2 shapes with active QJL residual
    {
        int B = 8, S = 64, D = 64, C = 16;
        std::vector<float> Pi, S_mat;
        make_rotation(Pi, D, rng);
        S_mat.resize((size_t)D * D);
        for (auto& v : S_mat) v = nd(rng);
        std::vector<float> cb = make_cb(C);
        std::vector<float> Q((size_t)B * D), K((size_t)S * D);
        for (auto& v : Q) v = 0.5f * nd(rng);
        for (auto& v : K) v = 0.3f * nd(rng);
        std::vector<uint8_t> ki; std::vector<int8_t> sg; std::vector<float> gm;
        encode_keys(K, Pi, S_mat, cb, ki, sg, gm, S, D, C, rng);
        if (!run_case(Q, ki, sg, gm, Pi, S_mat, cb, B, S, D, C, true, "pow2")) return 1;
    }
    // D=256 upper bound, non-power-of-2 D=50/C=256
    {
        int B = 3, S = 30, D = 50, C = 256;
        std::vector<float> Pi, S_mat;
        make_rotation(Pi, D, rng);
        S_mat.resize((size_t)D * D);
        for (auto& v : S_mat) v = nd(rng);
        std::vector<float> cb = make_cb(C);
        std::vector<float> Q((size_t)B * D), K((size_t)S * D);
        for (auto& v : Q) v = 0.5f * nd(rng);
        for (auto& v : K) v = 0.3f * nd(rng);
        std::vector<uint8_t> ki; std::vector<int8_t> sg; std::vector<float> gm;
        encode_keys(K, Pi, S_mat, cb, ki, sg, gm, S, D, C, rng);
        if (!run_case(Q, ki, sg, gm, Pi, S_mat, cb, B, S, D, C, true, "D50-C256")) return 1;
    }
    {
        int B = 16, S = 128, D = 256, C = 16;
        std::vector<float> Pi, S_mat;
        make_rotation(Pi, D, rng);
        S_mat.resize((size_t)D * D);
        for (auto& v : S_mat) v = nd(rng);
        std::vector<float> cb = make_cb(C);
        std::vector<float> Q((size_t)B * D), K((size_t)S * D);
        for (auto& v : Q) v = 0.5f * nd(rng);
        for (auto& v : K) v = 0.3f * nd(rng);
        std::vector<uint8_t> ki; std::vector<int8_t> sg; std::vector<float> gm;
        encode_keys(K, Pi, S_mat, cb, ki, sg, gm, S, D, C, rng);
        if (!run_case(Q, ki, sg, gm, Pi, S_mat, cb, B, S, D, C, true, "D256")) return 1;
    }
    // realistic 16x4096 D=128
    {
        int B = 16, S = 4096, D = 128, C = 16;
        std::vector<float> Pi, S_mat;
        make_rotation(Pi, D, rng);
        S_mat.resize((size_t)D * D);
        for (auto& v : S_mat) v = nd(rng);
        std::vector<float> cb = make_cb(C);
        std::vector<float> Q((size_t)B * D), K((size_t)S * D);
        for (auto& v : Q) v = 0.5f * nd(rng);
        for (auto& v : K) v = 0.3f * nd(rng);
        std::vector<uint8_t> ki; std::vector<int8_t> sg; std::vector<float> gm;
        encode_keys(K, Pi, S_mat, cb, ki, sg, gm, S, D, C, rng);
        if (!run_case(Q, ki, sg, gm, Pi, S_mat, cb, B, S, D, C, false, "realistic")) return 1;
    }
    // perf shape B=32, S=32768, D=128, C=16 — sampled cells
    {
        int B = 32, S = 32768, D = 128, C = 16;
        std::vector<float> Pi, S_mat;
        make_rotation(Pi, D, rng);
        S_mat.resize((size_t)D * D);
        for (auto& v : S_mat) v = nd(rng);
        std::vector<float> cb = make_cb(C);
        std::vector<float> Q((size_t)B * D), K((size_t)S * D);
        for (auto& v : Q) v = 0.5f * nd(rng);
        for (auto& v : K) v = 0.3f * nd(rng);
        std::vector<uint8_t> ki; std::vector<int8_t> sg; std::vector<float> gm;
        encode_keys(K, Pi, S_mat, cb, ki, sg, gm, S, D, C, rng);
        if (!run_case(Q, ki, sg, gm, Pi, S_mat, cb, B, S, D, C, false, "perf-shape")) return 1;
    }
    printf("turboquant-attention: all ok\n");
    return 0;
}
