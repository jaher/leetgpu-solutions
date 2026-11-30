# MoE token dispatch (LeetGPU #91, medium) — Triton on the GB10
# (sm_121). E-pass stable compaction (the CUDA design): per expert e,
# one kernel pass computes each matching token's rank as an exclusive
# prefix of the one-hot flag (chunked cumsum inside one program per
# pass — T <= 65536 fits a single program's chunk loop), then a
# second pass scatters rows. Counts from a separate one-kernel
# histogram (benign duplicate-free — one thread per token writes its
# expert's count via a per-expert atomic-free fold: each program
# sums its chunk locally and one designated program folds... simpler:
# the per-pass rank machinery gives counts for free — count[e] =
# total flag sum of pass e, written by the scan program).
import torch
import triton
import triton.language as tl


@triton.jit
def _rank_scatter_kernel(x_ptr, ei_ptr, dx_ptr, tc_ptr, T, D, e,
                         cap, CH: tl.constexpr):
    # one program: pass over all T tokens, chunked; maintains the
    # running per-expert counter (single program => index order)
    rank = tl.zeros((), dtype=tl.int32)
    for t0 in range(0, T, CH):
        ts = t0 + tl.arange(0, CH)
        tm = ts < T
        ev = tl.load(ei_ptr + ts, mask=tm, other=-1)
        flag = ((ev == e) & tm).to(tl.int32)
        # exclusive prefix within the chunk (index order)
        prec = tl.cumsum(flag, axis=0) - flag
        # scatter rows: one lane per matching token, D elements looped
        # — gather-free: iterate chunk lanes scalar-style via store
        # with computed destinations
        dest = rank + prec
        # rows: for each lane with flag==1, copy D values. Vectorize
        # over D via a 2-D store per lane? Instead: mask-store the
        # whole (CH, D_BLOCK) tile loop.
        for d0 in range(0, D, 256):
            ds = d0 + tl.arange(0, 256)
            dm = ds < D
            xv = tl.load(x_ptr + ts[:, None] * D + ds[None, :],
                         mask=(flag == 1)[:, None] & dm[None, :],
                         other=0.0)
            tl.store(dx_ptr + (e * cap)[:, None] * 0 + dest[:, None] * D +
                     ds[None, :] + e * cap * D,
                     xv, mask=(flag == 1)[:, None] & dm[None, :])
        rank += tl.sum(flag, axis=0)
    tl.store(tc_ptr + e, rank)


def solve(x: torch.Tensor, expert_idx: torch.Tensor,
          dispatched_x: torch.Tensor, token_counts: torch.Tensor,
          T: int, D: int, E: int, capacity: int):
    dispatched_x.zero_()
    for e in range(E):
        _rank_scatter_kernel[(1,)](x, expert_idx, dispatched_x,
                                   token_counts, T, D, e, capacity,
                                   CH=1024, num_warps=4)
