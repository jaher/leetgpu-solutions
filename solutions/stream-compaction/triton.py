# Stream compaction (LeetGPU #72) — Triton on the GB10 (sm_121).
# Order-preserving keep-positive. Two-kernel prefix-rank scheme:
#   1. per-block mask counts (exclusive prefix via the #16 two-level
#      scan over the 0/1 mask — reuse of the prefix-sum kernels),
#   2. scatter: each element with mask=1 writes to out[rank] where
#      rank = exclusive-prefix of its mask within the whole array.
# Exact (positions are integers).
import torch
import triton
import triton.language as tl


@triton.jit
def _mask_scan_kernel(a_ptr, incl_ptr, part_ptr, n, BLOCK: tl.constexpr):
    # per-block INCLUSIVE scan of the mask (0/1 as int32) + block totals
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    m = (a > 0.0).to(tl.int32)
    s = tl.cumsum(m, axis=0)
    tl.store(incl_ptr + offs, s, mask=mask)
    tl.store(part_ptr + pid, tl.sum(m))


@triton.jit
def _scan_small_kernel(part_ptr, sp_ptr, nb, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < nb
    v = tl.load(part_ptr + offs, mask=mask, other=0)
    s = tl.cumsum(v, axis=0)
    tl.store(sp_ptr + offs, s, mask=mask)


@triton.jit
def _add_off_scatter_kernel(a_ptr, incl_ptr, sp_ptr, o_ptr, n,
                            BLOCK: tl.constexpr):
    # per element: rank = incl[i] - mask[i] + (exclusive block offset =
    # sp[pid-1]); scatter positives to out[rank]
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    incl = tl.load(incl_ptr + offs, mask=mask, other=0)
    off = tl.where(pid > 0, tl.load(sp_ptr + pid - 1, mask=pid > 0, other=0),
                   0)
    m = (a > 0.0).to(tl.int32)
    rank = incl - m + off
    tl.store(o_ptr + rank, a, mask=mask & (m == 1))


def solve(a: torch.Tensor, out: torch.Tensor, n: int):
    BLOCK = 2048
    nb = (n + BLOCK - 1) // BLOCK
    incl = torch.empty(n, device=a.device, dtype=torch.int32)
    part = torch.empty(nb, device=a.device, dtype=torch.int32)
    _mask_scan_kernel[(nb,)](a, incl, part, n, BLOCK=BLOCK)
    if nb > 1:
        sp = torch.empty(nb, device=a.device, dtype=torch.int32)
        _scan_small_kernel[(1,)](part, sp, nb, BLOCK=2048)
        _add_off_scatter_kernel[(nb,)](a, incl, sp, out, n, BLOCK=BLOCK)
    else:
        _add_off_scatter_kernel[(nb,)](a, incl, part, out, n, BLOCK=BLOCK)
