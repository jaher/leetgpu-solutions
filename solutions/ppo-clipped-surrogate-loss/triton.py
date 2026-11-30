# PPO Clipped Surrogate Loss (LeetGPU #107) — Triton on the GB10
# (sm_121). Per-token surrogate in fp32, but the scalar reduction is
# split: each program accumulates a PARTIAL SUM in fp64 over its chunk
# of the flattened (B*S) tokens; a second kernel folds the partials in
# fp64 and writes output[0] = -total/(B*S) (the two-level partials
# template — a single fp32 atomic-free whole-array sum would drift
# past the 1e-4 bar at 4.19M elements).
import torch
import triton
import triton.language as tl


@triton.jit
def _partial_kernel(a_ptr, lp_ptr, lpo_ptr, part_ptr, N, eps,
                    BLK: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BLK + tl.arange(0, BLK)
    m = r < N
    a = tl.load(a_ptr + r, mask=m, other=0.0)
    lp = tl.load(lp_ptr + r, mask=m, other=0.0)
    lpo = tl.load(lpo_ptr + r, mask=m, other=0.0)
    ratio = tl.exp(lp - lpo)
    rc = tl.minimum(1.0 + eps, tl.maximum(1.0 - eps, ratio))
    L = tl.minimum(ratio * a, rc * a)
    part = tl.sum(L.to(tl.float64), axis=0)
    tl.store(part_ptr + pid, part)


@triton.jit
def _fold_kernel(part_ptr, out_ptr, NP, N, NB: tl.constexpr):
    rp = tl.arange(0, NB)
    pm = rp < NP
    parts = tl.load(part_ptr + rp, mask=pm, other=0.0)
    total = tl.sum(parts, axis=0)
    tl.store(out_ptr, -total / N.to(tl.float64))


def solve(advantages: torch.Tensor, log_pi: torch.Tensor,
          log_pi_old: torch.Tensor, output: torch.Tensor, clip_eps: float,
          B: int, S: int):
    N = B * S
    BLK = 4096
    NP = (N + BLK - 1) // BLK
    parts = torch.empty(NP, device="cuda", dtype=torch.float64)
    _partial_kernel[(NP,)](advantages.view(-1), log_pi.view(-1),
                           log_pi_old.view(-1), parts, N, clip_eps, BLK=BLK,
                           num_warps=8)
    NB = max(1024, 1 << (NP - 1).bit_length())
    _fold_kernel[(1,)](parts, output, NP, N, NB=NB, num_warps=8)
