# Integral image (LeetGPU #77) — Triton on the GB10 (sm_121).
# Two-pass, same order as the harness reference (row scan then column
# scan), one BLOCK-wide chunk per program with a serial fp32 scan by a
# single lane followed by a per-lane offset add:
#   1. _rowscan_kernel: per row-chunk serial cumsum + chunk totals,
#   2. host folds row-chunk offsets,
#   3. _colscan_kernel: per column-chunk serial cumsum + chunk totals,
#   4. host folds column-chunk offsets.
# fp32 throughout (matches the reference arithmetic class; tolerance is
# scaled with table size).
import torch
import triton
import triton.language as tl


@triton.jit
def _rowscan_kernel(x_ptr, o_ptr, tot_ptr, h, w, CHUNK: tl.constexpr):
    # one program per (row, w-chunk); scalar serial scan of CHUNK elements
    r = tl.program_id(0)
    pc = tl.program_id(1)
    base = r * w + pc * CHUNK
    run = 0.0
    for j in range(0, CHUNK):
        col = pc * CHUNK + j
        m = col < w
        v = tl.load(x_ptr + base + j, mask=m, other=0.0)
        run += v
        tl.store(o_ptr + base + j, run, mask=m)
    tl.store(tot_ptr + r * tl.num_programs(1) + pc, run)


@triton.jit
def _colscan_kernel(x_ptr, o_ptr, tot_ptr, h, w, CHUNK: tl.constexpr):
    # one program per (column, h-chunk); serial scan down the column
    c = tl.program_id(0)
    pr = tl.program_id(1)
    run = 0.0
    for i in range(0, CHUNK):
        row = pr * CHUNK + i
        m = row < h
        v = tl.load(x_ptr + row * w + c, mask=m, other=0.0)
        run += v
        tl.store(o_ptr + row * w + c, run, mask=m)
    tl.store(tot_ptr + c * tl.num_programs(1) + pr, run)


def solve(inp: torch.Tensor, out: torch.Tensor, h: int, w: int):
    dev = inp.device
    CHUNK = 256
    # pass 1: row scans
    tot = torch.empty(h * ((w + CHUNK - 1) // CHUNK), device=dev,
                      dtype=torch.float32)
    _rowscan_kernel[(h, (w + CHUNK - 1) // CHUNK)](inp, out, tot, h, w,
                                                   CHUNK=CHUNK, num_warps=1)
    tt = tot.view(h, -1)
    offs = torch.cumsum(tt, dim=1) - tt  # exclusive chunk offsets
    exp = torch.arange(w, device=dev) // CHUNK
    out += offs.gather(1, exp.unsqueeze(0).expand(h, -1))
    # pass 2: column scans (read from out, write back)
    tot2 = torch.empty(w * ((h + CHUNK - 1) // CHUNK), device=dev,
                       dtype=torch.float32)
    _colscan_kernel[(w, (h + CHUNK - 1) // CHUNK)](out, out, tot2, h, w,
                                                   CHUNK=CHUNK, num_warps=1)
    tt2 = tot2.view(w, -1)
    offs2 = torch.cumsum(tt2, dim=1) - tt2
    exp2 = torch.arange(h, device=dev) // CHUNK
    out += offs2.gather(1, exp2.unsqueeze(0).expand(w, -1)).t()
