# Fused Mamba-2 SSD Scan (LeetGPU #154, hard) — Triton.
# Thread per (b, h, p): each thread owns state ROW p of the
# (head_dim, state_dim) state as a BLOCK_N vector; the sequential scan
# runs in-thread — decay the row (scalar decay), rank-1 update
# += delta * x[p] * B_t, readout acc = dot(S_row, C_t) + D[p]... no,
# D is per-head: acc_p = dot(S_row, C_t) + D[h]*x[p] — then gated by
# silu(z). One pass over t per thread; all math fp64.
import torch
import triton
import triton.language as tl


@triton.jit
def _ssd_kernel(x_ptr, dt_ptr, dtb_ptr, A_ptr, B_ptr, C_ptr, D_ptr,
                z_ptr, y_ptr, seq_len, H, P, G, N,
                BLOCK_N: tl.constexpr):
    t_b = tl.program_id(0)
    t_h = tl.program_id(1)
    p = tl.program_id(2)
    offs_n = tl.arange(0, BLOCK_N)
    nm = offs_n < N
    g = t_h // (H // G)
    # per-thread state row p (fp64), zero-initialized
    S = tl.zeros((BLOCK_N,), dtype=tl.float64)
    av = tl.load(A_ptr + t_h).to(tl.float64)
    dtbv = tl.load(dtb_ptr + t_h).to(tl.float64)
    Dv = tl.load(D_ptr + t_h).to(tl.float64)
    for t in range(0, seq_len):
        u = tl.load(dt_ptr + (t_b * seq_len + t) * H + t_h).to(tl.float64) \
            + dtbv
        # stable softplus
        au = tl.where(u >= 0, u, -u)
        delta = tl.maximum(u, 0.0) + tl.log(1.0 + tl.exp(-au))
        decay = tl.exp(av * delta)
        S = S * decay
        xv = tl.load(x_ptr + ((t_b * seq_len + t) * H + t_h) * P + p).to(
            tl.float64)
        Bv = tl.load(B_ptr + ((t_b * seq_len + t) * G + g) * N + offs_n,
                     mask=nm, other=0.0).to(tl.float64)
        S += delta * xv * Bv
        Cv = tl.load(C_ptr + ((t_b * seq_len + t) * G + g) * N + offs_n,
                     mask=nm, other=0.0).to(tl.float64)
        acc = tl.sum(S * Cv, axis=0) + Dv * xv
        zv = tl.load(z_ptr + ((t_b * seq_len + t) * H + t_h) * P + p).to(
            tl.float64)
        silu = zv / (1.0 + tl.exp(-zv))
        tl.store(y_ptr + ((t_b * seq_len + t) * H + t_h) * P + p,
                 (acc * silu).to(tl.float32))


def solve(x, dt, dt_bias, A, B, C, D, z, y, batch, seq_len, num_heads,
          head_dim, num_groups, state_dim):
    _ssd_kernel[(batch, num_heads, head_dim)](
        x.contiguous(), dt.contiguous(), dt_bias.contiguous(),
        A.contiguous(), B.contiguous(), C.contiguous(), D.contiguous(),
        z.contiguous(), y, seq_len, num_heads, head_dim, num_groups,
        state_dim, triton.next_power_of_2(state_dim))
