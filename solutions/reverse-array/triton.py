# Reverse array (LeetGPU #19) — Triton on the GB10 (sm_121).
# In-place reversal: thread i reads element i and writes element n-1-i.
# To avoid write-write races the kernel logically swaps pairs: threads in
# the first half move their element to the mirrored slot, threads in the
# second half do nothing (each pair is handled exactly once).
import torch
import triton
import triton.language as tl


@triton.jit
def _reverse_kernel(ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    half = n // 2
    mask = offs < half
    v = tl.load(ptr + offs, mask=mask)
    mirror = n - 1 - offs
    w = tl.load(ptr + mirror, mask=mask)
    tl.store(ptr + mirror, v, mask=mask)
    tl.store(ptr + offs, w, mask=mask)
    # odd middle element (n odd): untouched — a self-swap


def solve(inp: torch.Tensor, n: int):
    BLOCK = 1024
    half = n // 2
    if half == 0:
        return
    grid = ((half + BLOCK - 1) // BLOCK,)
    _reverse_kernel[grid](inp, n, BLOCK=BLOCK)
