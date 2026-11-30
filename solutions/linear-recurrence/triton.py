# Linear Recurrence (LeetGPU #82) — Triton on the GB10 (sm_121).
# Two-level scan over the associative pair op (a1,x1)⊕(a2,x2) =
# (a1·a2, a2·x1+x2). Level 1: one program per (batch, chunk of BLOCK);
# in-chunk Hillis-Steele scan (log2(BLOCK) shifted steps, each lane
# keeps its own (a-prod, carry) pair), stores the scanned h chunk AND
# the per-lane a-products (needed to rescale by the incoming carry).
# Level 2: one program per (batch, chunk) — serially folds the chunk
# aggregates (last lane's pair) of all preceding chunks into a carry
# prefix, then h[t] += a-prod[t] · carry. fp32 math.
import torch
import triton
import triton.language as tl


@triton.jit
def _scan_kernel(a_ptr, x_ptr, h_ptr, ap_ptr, pa_ptr, px_ptr,
                 L, NC, BLOCK: tl.constexpr):
    pb = tl.program_id(0)          # batch
    pc = tl.program_id(1)          # chunk
    base = pb * L + pc * BLOCK
    r = tl.arange(0, BLOCK)
    am = (pc * BLOCK + r) < L
    a = tl.load(a_ptr + base + r, mask=am, other=0.0)
    x = tl.load(x_ptr + base + r, mask=am, other=0.0)
    # Hillis-Steele inclusive scan of the pair op; lanes with r < d keep
    # their identity (a=own, x=own) — identity of ⊕ on the LEFT is
    # (1, 0), and lane r combines with lane r-d only when r >= d.
    # Hillis-Steele doubling: each step combines the CURRENT (updated)
    # register values from lane r-d — loading the ORIGINAL global values
    # here was bug #2 (combines stale non-doubled windows). Triton 3.8
    # has tl.gather for register-tensor lane indexing; clamp out-of-range
    # indices to lane 0 and discard via take.
    d = 1
    while d < BLOCK:
        idx = tl.minimum(tl.maximum(r - d, 0), BLOCK - 1)
        take = r >= d
        ad = tl.gather(a, idx, 0)
        xd = tl.gather(x, idx, 0)
        # pair op: (a1,x1)⊕(a2,x2) = (a1·a2, a2·x1 + x2) — the LEFT
        # element is the earlier lane, so the OWN (right) a scales the
        # LEFT x (swapping these operands was bug #1).
        x = tl.where(take, a * xd + x, x)
        a = tl.where(take, a * ad, a)
        d *= 2
    tl.store(h_ptr + base + r, x, mask=am)
    tl.store(ap_ptr + base + r, a, mask=am)   # per-lane a-products
    last = BLOCK - 1
    pa = tl.sum(tl.where(r == last, a, 0.0), axis=0)
    px = tl.sum(tl.where(r == last, x, 0.0), axis=0)
    tl.store(pa_ptr + pb * NC + pc, pa)
    tl.store(px_ptr + pb * NC + pc, px)


@triton.jit
def _fix_kernel(h_ptr, ap_ptr, pa_ptr, px_ptr, L, NC, BLOCK: tl.constexpr):
    pb = tl.program_id(0)
    pc = tl.program_id(1)
    base = pb * L + pc * BLOCK
    r = tl.arange(0, BLOCK)
    am = (pc * BLOCK + r) < L
    # carry pair arriving at this chunk = fold of aggregates [0, pc)
    carry_a = 1.0
    carry_x = 0.0
    for c in range(0, pc):
        ca = tl.load(pa_ptr + pb * NC + c)
        cx = tl.load(px_ptr + pb * NC + c)
        carry_x = ca * carry_x + cx
        carry_a = carry_a * ca
    h = tl.load(h_ptr + base + r, mask=am, other=0.0)
    ap = tl.load(ap_ptr + base + r, mask=am, other=0.0)
    h = h + ap * carry_x
    tl.store(h_ptr + base + r, h, mask=am)


def solve(a: torch.Tensor, x: torch.Tensor, h: torch.Tensor,
          B: int, L: int):
    BLOCK = 128
    NC = (L + BLOCK - 1) // BLOCK
    ap = torch.empty(B, L, device="cuda", dtype=torch.float32)
    pa = torch.empty(B, NC, device="cuda", dtype=torch.float32)
    px = torch.empty(B, NC, device="cuda", dtype=torch.float32)
    _scan_kernel[(B, NC)](a, x, h, ap, pa, px, L, NC, BLOCK=BLOCK)
    _fix_kernel[(B, NC)](h, ap, pa, px, L, NC, BLOCK=BLOCK)
