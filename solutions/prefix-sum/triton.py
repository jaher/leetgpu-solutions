# Prefix sum (LeetGPU #16) — Triton on the GB10 (sm_121).
# Two-level scan: per-block inclusive scan (tl.cumsum) + last-element
# store to partials; one block scans partials; per-block offset add.
# (Triton's tl.cumsum gives a block-level inclusive scan in one op — the
# Hillis-Steele/Blelloch detail is the compiler's business.)
import torch
import triton
import triton.language as tl


@triton.jit
def _scan_kernel(x_ptr, o_ptr, part_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    s = tl.cumsum(x, axis=0)
    tl.store(o_ptr + offs, s, mask=mask)
    # block total = last valid element's scan value
    last = tl.min(tl.where(mask, offs, n))  # not needed; use sum instead
    tl.store(part_ptr + pid, tl.sum(x))


@triton.jit
def _scan_small_kernel(part_ptr, sp_ptr, nb, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < nb
    v = tl.load(part_ptr + offs, mask=mask, other=0.0)
    s = tl.cumsum(v, axis=0)
    tl.store(sp_ptr + offs, s, mask=mask)


@triton.jit
def _add_offsets_kernel(o_ptr, sp_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    # exclusive offset for this block: scanned partials[pid-1]
    off = tl.where(pid > 0, tl.load(sp_ptr + pid - 1, mask=pid > 0, other=0.0), 0.0)
    v = tl.load(o_ptr + offs, mask=mask, other=0.0)
    tl.store(o_ptr + offs, v + off, mask=mask)


def solve(inp: torch.Tensor, out: torch.Tensor, n: int):
    BLOCK = 2048
    grid = ((n + BLOCK - 1) // BLOCK,)
    nb = grid[0]
    part = torch.empty(nb, device=inp.device, dtype=torch.float32)
    sp = torch.empty(nb, device=inp.device, dtype=torch.float32)
    _scan_kernel[grid](inp, out, part, n, BLOCK=BLOCK)
    RB = 1024
    while RB < nb:
        RB *= 2
    _scan_small_kernel[(1,)](part, sp, nb, BLOCK=RB)
    _add_offsets_kernel[grid](out, sp, n, BLOCK=BLOCK)
