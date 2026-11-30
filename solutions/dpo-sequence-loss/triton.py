# DPO Sequence Loss (LeetGPU #108) — Triton on the GB10 (sm_121).
# Two-kernel partials reduction: per-chunk fp64 partial sums of the
# stable softplus (the z >= 0 / z < 0 split in-kernel — exp(-z) for
# z >= 0 stays in range; exp(z) for z < 0 with z > -88 is finite and
# the -z term dominates), then an fp64 fold writes output[0].
import torch
import triton
import triton.language as tl


@triton.jit
def _partial_kernel(clp_ptr, rlp_ptr, clr_ptr, rlr_ptr, part_ptr, B, beta,
                    BLK: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BLK + tl.arange(0, BLK)
    m = r < B
    c = tl.load(clp_ptr + r, mask=m, other=0.0).to(tl.float64)
    rj = tl.load(rlp_ptr + r, mask=m, other=0.0).to(tl.float64)
    cr = tl.load(clr_ptr + r, mask=m, other=0.0).to(tl.float64)
    rr = tl.load(rlr_ptr + r, mask=m, other=0.0).to(tl.float64)
    z = beta * ((c - rj) - (cr - rr))
    sp = tl.where(z >= 0.0, tl.log(1.0 + tl.exp(-z)),
                  -z + tl.log(1.0 + tl.exp(z)))
    sp = tl.where(m, sp, 0.0)   # masked lanes: z=0 would add log(2)
    tl.store(part_ptr + pid, tl.sum(sp, axis=0))


@triton.jit
def _fold_kernel(part_ptr, out_ptr, NP, B, NB: tl.constexpr):
    rp = tl.arange(0, NB)
    pm = rp < NP
    parts = tl.load(part_ptr + rp, mask=pm, other=0.0)
    tl.store(out_ptr, tl.sum(parts, axis=0) / (B * 1.0))


def solve(chosen_logps: torch.Tensor, rejected_logps: torch.Tensor,
          chosen_ref_logps: torch.Tensor, rejected_ref_logps: torch.Tensor,
          output: torch.Tensor, beta: float, B: int):
    BLK = 4096
    NP = (B + BLK - 1) // BLK
    parts = torch.empty(NP, device="cuda", dtype=torch.float64)
    _partial_kernel[(NP,)](chosen_logps, rejected_logps, chosen_ref_logps,
                           rejected_ref_logps, parts, B, beta, BLK=BLK,
                           num_warps=8)
    NB = max(1024, 1 << (NP - 1).bit_length())
    _fold_kernel[(1,)](parts, output, NP, B, NB=NB, num_warps=8)
