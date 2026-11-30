# Segmented exclusive prefix sum (LeetGPU #70) — Triton on the GB10.
# out[i] = exclusive prefix sum within i's segment. Decomposition route
# (exact, all on device):
#   g[i]  = exclusive GLOBAL prefix of values           (two-level scan,
#          the prefix-sum #16 kernels)
#   st[s] = g at each segment-start position (gathered on the host from
#          the flag positions — nseg << n)
#   out[i] = g[i] - st[seg[i]] with seg[i] = cumsum(flags)[i] - 1
# The seg gather and the start offsets are torch ops (device); the
# per-block scans are Triton.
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
    tl.store(part_ptr + pid, tl.sum(x))


@triton.jit
def _add_offsets_kernel(o_ptr, sp_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    off = tl.where(pid > 0, tl.load(sp_ptr + pid - 1, mask=pid > 0,
                                    other=0.0), 0.0)
    v = tl.load(o_ptr + offs, mask=mask, other=0.0)
    tl.store(o_ptr + offs, v + off, mask=mask)


def _exclusive_global_scan(x: torch.Tensor, n: int) -> torch.Tensor:
    """Exclusive global prefix in fp64 via the #16 two-level scan."""
    BLOCK = 2048
    nb = (n + BLOCK - 1) // BLOCK
    inc = torch.empty(n, device=x.device, dtype=torch.float64)
    part = torch.empty(nb, device=x.device, dtype=torch.float64)
    _scan_kernel[(nb,)](x.double(), inc, part, n, BLOCK=BLOCK)
    if nb > 1:
        sp = torch.empty(nb, device=x.device, dtype=torch.float64)
        _scan_kernel[(1,)](part, sp, part, nb, BLOCK=2048)
        _add_offsets_kernel[(nb,)](inc, sp, n, BLOCK=BLOCK)
    return inc - x.double()


def solve(values: torch.Tensor, flags: torch.Tensor, out: torch.Tensor,
          n: int):
    vd = values.double()
    g = _exclusive_global_scan(vd, n)
    seg = torch.cumsum(flags.double(), 0).long() - 1
    start_pos = torch.nonzero(flags == 1, as_tuple=False).view(-1)
    starts = g[start_pos]
    res = g - starts[seg]
    out.copy_(res.float())
