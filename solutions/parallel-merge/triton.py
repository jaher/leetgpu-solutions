# Parallel merge (LeetGPU #71) — Triton on the GB10 (sm_121).
# Counting-merge: for each element, its output rank = (index within its
# own array) + (count of the other array's elements strictly before it,
# with the A-first tie rule: for A elements count B <= them; for B
# elements count A strictly < them). Each program computes ranks for a
# BLOCK of A elements and a BLOCK of B elements via binary search over
# the other array per element (O(log n) per element, coalesced writes).
import torch
import triton
import triton.language as tl


@triton.jit
def _rank_a_kernel(a_ptr, b_ptr, rank_ptr, m, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ia = pid * BLOCK + tl.arange(0, BLOCK)
    amask = ia < m
    av = tl.load(a_ptr + ia, mask=amask, other=0.0)
    # for each a[i]: count of b[j] <= a[i] (A-first ties: a lands after
    # all equal b's... NO — reference takes A on ties (a <= b takes a),
    # so a[i]'s rank = ia + (count of b[j] < a[i])? Check: merge takes a
    # when a <= b. a[i] is placed after a[0..i-1] and after all b[j] with
    # b[j] < a[i]; b[j] == a[i] stays AFTER a[i] (a taken first). So rank
    # = ia + count(b[j] < a[i]).
    # count(b < a) via searchsorted-left semantics: binary search per lane
    lo = tl.zeros((BLOCK,), dtype=tl.int32)
    hi = tl.full((BLOCK,), 0, dtype=tl.int32) + n
    # manual binary search: count of b[j] < a[i] = lower_bound(a[i])
    lo = tl.zeros((BLOCK,), dtype=tl.int32)
    hi = tl.full((BLOCK,), n, dtype=tl.int32)
    for _ in range(0, 32):
        mid = (lo + hi) // 2
        in_rng = mid < n
        bv = tl.load(b_ptr + mid, mask=in_rng & amask, other=0.0)
        # b[mid] < a[i] -> move lo up
        go_right = in_rng & (bv < av)
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(go_right, hi, mid)
        done = lo >= hi
        if tl.min(done.to(tl.int32)) == 1:
            pass
    rank = ia + lo
    tl.store(rank_ptr + ia, rank, mask=amask)


@triton.jit
def _rank_b_kernel(a_ptr, b_ptr, rank_ptr, m, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ib = pid * BLOCK + tl.arange(0, BLOCK)
    bmask = ib < n
    bv = tl.load(b_ptr + ib, mask=bmask, other=0.0)
    # rank = ib + count(a[j] <= b[i]) (upper_bound: ties go to A first)
    lo = tl.zeros((BLOCK,), dtype=tl.int32)
    hi = tl.full((BLOCK,), m, dtype=tl.int32)
    for _ in range(0, 32):
        mid = (lo + hi) // 2
        in_rng = mid < m
        av = tl.load(a_ptr + mid, mask=in_rng & bmask, other=0.0)
        go_right = in_rng & (av <= bv)
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(go_right, hi, mid)
    rank = ib + lo
    tl.store(rank_ptr + m + ib, rank, mask=bmask)


@triton.jit
def _scatter_kernel(x_ptr, rank_ptr, o_ptr, cnt, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < cnt
    v = tl.load(x_ptr + i, mask=mask, other=0.0)
    r = tl.load(rank_ptr + i, mask=mask, other=0)
    tl.store(o_ptr + r, v, mask=mask)


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
          m: int, n: int):
    dev = a.device
    BLOCK = 1024
    rank = torch.empty(m + n, device=dev, dtype=torch.int64)
    if m > 0:
        _rank_a_kernel[((m + BLOCK - 1) // BLOCK,)](a, b, rank, m, n,
                                                    BLOCK=BLOCK, num_warps=4)
    if n > 0:
        _rank_b_kernel[((n + BLOCK - 1) // BLOCK,)](a, b, rank, m, n,
                                                    BLOCK=BLOCK, num_warps=4)
    _scatter_kernel[((m + n + BLOCK - 1) // BLOCK,)](
        torch.cat([a, b]), rank, c, m + n, BLOCK=BLOCK, num_warps=4)
