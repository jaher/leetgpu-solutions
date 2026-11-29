# Rainbow table (LeetGPU #24) — Triton on the GB10 (sm_121).
# FNV-1a hash (4 byte-lane rounds, 32-bit truncated) applied R times per
# element, entirely in uint32 arithmetic on device.
import torch
import triton
import triton.language as tl

FNV_PRIME = tl.constexpr(16777619)
OFFSET_BASIS = tl.constexpr(2166136261)


@triton.jit
def _fnv_kernel(x_ptr, o_ptr, n, r, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    cur = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.uint32)
    for _ in range(r):
        # FNV-1a over the 4 bytes of cur, starting from the offset basis
        h = (OFFSET_BASIS + tl.zeros_like(cur)).to(tl.uint32)
        for byte_pos in tl.static_range(4):
            byte = ((cur >> (byte_pos * 8)) & 0xFF).to(tl.uint32)
            h = (h ^ byte) * FNV_PRIME
        cur = h
    tl.store(o_ptr + offs, cur, mask=mask)


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, r: int):
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    _fnv_kernel[grid](inp, out, n, r, BLOCK=BLOCK)
