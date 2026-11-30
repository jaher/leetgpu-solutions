# Min-P Sampling (LeetGPU #104) — Triton on the GB10 (sm_121). One
# program per row: two chunked passes over V — pass 1 finds the row
# max of the logits; pass 2 computes exp(z - m), zeroes e < min_p,
# accumulates the denominator; pass 3 recomputes exp and stores
# e/denom with the mask (exp recomputed rather than stored — V up to
# 200k doesn't fit scratch at these tolerances and the recompute is
# cheap). fp32 matching the reference's float accumulation.
import torch
import triton
import triton.language as tl


@triton.jit
def _minp_kernel(z_ptr, p_ptr, V, min_p, BV: tl.constexpr):
    b = tl.program_id(0)
    rv = tl.arange(0, BV)
    # pass 1: row max
    m = tl.full((), float("-inf"), dtype=tl.float32)
    for v0 in range(0, V, BV):
        vv = v0 + rv
        vm = vv < V
        z = tl.load(z_ptr + b * V + vv, mask=vm, other=float("-inf"))
        m = tl.maximum(m, tl.max(z, axis=0))
    # pass 2: exp + mask + denominator
    denom = tl.zeros((), dtype=tl.float32)
    for v0 in range(0, V, BV):
        vv = v0 + rv
        vm = vv < V
        z = tl.load(z_ptr + b * V + vv, mask=vm, other=0.0)
        e = tl.exp(z - m)
        e = tl.where(vm & (e >= min_p), e, 0.0)
        denom += tl.sum(e, axis=0)
    # pass 3: store normalized
    for v0 in range(0, V, BV):
        vv = v0 + rv
        vm = vv < V
        z = tl.load(z_ptr + b * V + vv, mask=vm, other=0.0)
        e = tl.exp(z - m)
        e = tl.where(vm & (e >= min_p), e, 0.0)
        tl.store(p_ptr + b * V + vv, e / denom, mask=vm)


def solve(logits: torch.Tensor, probs: torch.Tensor, min_p: float,
          B: int, V: int):
    BV = 4096
    _minp_kernel[(B,)](logits, probs, V, min_p, BV=BV, num_warps=8)
