# Categorical cross-entropy loss (LeetGPU #25) — Triton on the GB10.
# Row-parallel: one program per row computes stable log-sum-exp via a
# C-chunk loop (max via running max + rescale, sum via running sum), then
# subtracts the true logit; per-row losses go to partials, one-block
# reduce averages. C is runtime (up to 1000).
import torch
import triton
import triton.language as tl


@triton.jit
def _row_loss_kernel(lg_ptr, lab_ptr, part_ptr, C, BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    m = float("-inf")
    s = 0.0
    # pass 1: running max
    for c0 in range(0, C, BLOCK_C):
        cc = c0 + tl.arange(0, BLOCK_C)
        cmask = cc < C
        v = tl.load(lg_ptr + row * C + cc, mask=cmask, other=float("-inf"))
        m = tl.maximum(m, tl.max(v))
    # pass 2: sum of exp(x - m)
    for c0 in range(0, C, BLOCK_C):
        cc = c0 + tl.arange(0, BLOCK_C)
        cmask = cc < C
        v = tl.load(lg_ptr + row * C + cc, mask=cmask, other=float("-inf"))
        s += tl.sum(tl.exp(v - m))
    lse = m + tl.log(s)
    lab = tl.load(lab_ptr + row)
    true_logit = tl.load(lg_ptr + row * C + lab)
    tl.store(part_ptr + row, lse - true_logit)


@triton.jit
def _meankernel(part_ptr, out_ptr, nb, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < nb
    v = tl.load(part_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr, tl.sum(v) / nb)


def solve(logits: torch.Tensor, true_labels: torch.Tensor,
          loss: torch.Tensor, n: int, c: int):
    part = torch.empty(n, device=logits.device, dtype=torch.float32)
    BC = 256
    _row_loss_kernel[(n,)](logits, true_labels, part, c, BLOCK_C=BC)
    RB = 1024
    while RB < n:
        RB *= 2
    _meankernel[(1,)](part, loss, n, BLOCK=RB)
