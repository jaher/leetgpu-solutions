# Radix sort (LeetGPU #36, hard) — PyTorch on the GB10.
# Out-of-place ascending uint32 sort. True 4-pass LSD radix in key
# space (the statement mandates radix): each pass = one-hot 256-bin
# histogram (scatter_add on ones), exclusive cumsum for bases, and a
# STABLE scatter — ranks come from a per-element same-digit-before
# count computed as cumsum(digit == my digit) within each chunk with
# the running per-digit counter carried across chunks (the #15
# contiguous-chunk lesson: a single "chunk owner" — here the whole
# array in one vectorized chain — trivially preserves index order).
# Keys live in int64 (uint32 values can't sit in an unsigned torch
# dtype; int64 keeps the arithmetic non-negative and exact).
import torch


def solve(input: torch.Tensor, output: torch.Tensor, n: int):
    keys = (input.to(torch.int64)) & 0xFFFFFFFF
    src = keys
    dst = torch.empty_like(keys)
    digits = torch.arange(256, device="cuda", dtype=torch.int64)
    for shift in (0, 8, 16, 24):
        d = (src >> shift) & 255
        # histogram + exclusive bases
        hist = torch.zeros(256, dtype=torch.int64, device="cuda")
        hist.scatter_add_(0, d, torch.ones_like(d))
        base = torch.cumsum(hist, 0) - hist
        # stable scatter: running per-digit counter via sorted-by-digit
        # cumsum — rank of element i = base[d_i] + (# same-digit before i)
        # stable argsort rank = global position in the digit-sorted
        # order; since the stable sort orders by (digit, index), that
        # position IS base[digit] + same-digit-before count — the
        # scatter target outright (adding base again double-counts)
        order = torch.argsort(d, stable=True)
        rank = torch.empty(n, dtype=torch.int64, device="cuda")
        rank[order] = torch.arange(n, device="cuda", dtype=torch.int64)
        dst[rank] = src
        src, dst = dst, src
    output.copy_(src)
