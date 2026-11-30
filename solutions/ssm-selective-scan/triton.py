# SSM selective scan (LeetGPU #94, medium) — Triton on the GB10
# (sm_121). Thread-per-(b,d) sequential scan (the #110 GAE pattern):
# one program per (b, d) pair walks T steps carrying the N-wide
# state vector in registers (N <= 64 fits a BD=64 padded register
# row); per step: abar = exp(delta*A[d,:]) (recomputed — fp64 exp),
# h = abar*h + delta*B[b,t]*u, then the C-dot + skip written
# directly. B*D programs x T sequential steps; all loads vectorized
# over the state axis.
import torch
import triton
import triton.language as tl


@triton.jit
def _scan_kernel(u_ptr, d_ptr, a_ptr, b_ptr, c_ptr, s_ptr, y_ptr,
                 T, D, N, BD: tl.constexpr):
    bd = tl.program_id(0)
    b = bd // D
    d = bd % D
    nvec = tl.arange(0, BD)
    nmask = nvec < N
    a = tl.load(a_ptr + d * N + nvec, mask=nmask, other=0.0).to(tl.float32)
    sk = tl.load(s_ptr + d).to(tl.float32)
    h = tl.zeros((BD,), dtype=tl.float32)
    for t in range(0, T):
        dt = tl.load(d_ptr + (b * T + t) * D + d).to(tl.float32)
        ut = tl.load(u_ptr + (b * T + t) * D + d).to(tl.float32)
        bt = tl.load(b_ptr + (b * T + t) * N + nvec, mask=nmask,
                     other=0.0).to(tl.float32)
        abar = tl.exp(dt * a)
        h = abar * h + dt * bt * ut
        ct = tl.load(c_ptr + (b * T + t) * N + nvec, mask=nmask,
                     other=0.0).to(tl.float32)
        yv = tl.sum(tl.where(nmask, ct * h, 0.0), axis=0) + sk * ut
        tl.store(y_ptr + (b * T + t) * D + d, yv.to(tl.float32))


def solve(u: torch.Tensor, delta: torch.Tensor, A: torch.Tensor,
          B: torch.Tensor, C: torch.Tensor, skip: torch.Tensor,
          y: torch.Tensor, batch: int, seq_len: int, d_model: int,
          d_state: int):
    BD = max(16, triton.next_power_of_2(d_state))
    _scan_kernel[(batch * d_model,)](u, delta, A, B, C, skip, y,
                                     seq_len, d_model, d_state, BD=BD,
                                     num_warps=1)
