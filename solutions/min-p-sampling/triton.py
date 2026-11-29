# Min-P sampling (LeetGPU #104) — Triton on the GB10 (sm_121).
# Row-wise: one program per (row, V-chunk). Pass 1 per row: chunked max
# via atomic_max into a per-row scalar (B rows -> B addresses, low
# contention). Pass 2: exp(x - m), threshold, per-row exp-sum partials
# into a (B, nb_blocks_per_row) buffer + host-side per-row reduce is too
# much traffic — instead pass 2 stores masked exps, pass 3 (one program
# per row) sums the row with a chunk loop and pass 4 normalizes. Four
# small kernels, no host syncs between.
import torch
import triton
import triton.language as tl


@triton.jit
def _rowmax_kernel(x_ptr, m_ptr, V, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cpid = tl.program_id(1)
    offs = row * V + cpid * BLOCK + tl.arange(0, BLOCK)
    mask = (cpid * BLOCK + tl.arange(0, BLOCK)) < V
    v = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
    tl.atomic_max(m_ptr + row, tl.max(v))


@triton.jit
def _maskexp_kernel(x_ptr, m_ptr, o_ptr, V, min_p, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cpid = tl.program_id(1)
    offs = row * V + cpid * BLOCK + tl.arange(0, BLOCK)
    mask = (cpid * BLOCK + tl.arange(0, BLOCK)) < V
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    m = tl.load(m_ptr + row)
    e = tl.exp(x - m)
    e = tl.where(e >= min_p, e, 0.0)
    tl.store(o_ptr + offs, e, mask=mask)


@triton.jit
def _rowsum_kernel(o_ptr, s_ptr, V, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    acc = 0.0
    for v0 in range(0, V, BLOCK):
        offs = v0 + tl.arange(0, BLOCK)
        mask = offs < V
        v = tl.load(o_ptr + row * V + offs, mask=mask, other=0.0)
        acc += tl.sum(v)
    tl.store(s_ptr + row, acc)


@triton.jit
def _norm_kernel(o_ptr, s_ptr, V, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cpid = tl.program_id(1)
    offs = row * V + cpid * BLOCK + tl.arange(0, BLOCK)
    mask = (cpid * BLOCK + tl.arange(0, BLOCK)) < V
    v = tl.load(o_ptr + offs, mask=mask, other=0.0)
    s = tl.load(s_ptr + row)
    tl.store(o_ptr + offs, v / s, mask=mask)


def solve(logits: torch.Tensor, probs: torch.Tensor, min_p: float,
          b: int, v: int):
    BLOCK = 1024
    grid = (b, (v + BLOCK - 1) // BLOCK)
    m = torch.full((b,), float("-inf"), device=logits.device)
    s = torch.zeros(b, device=logits.device)
    _rowmax_kernel[grid](logits, m, v, BLOCK=BLOCK)
    _maskexp_kernel[grid](logits, m, probs, v, min_p, BLOCK=BLOCK)
    _rowsum_kernel[(b,)](probs, s, v, BLOCK=BLOCK)
    _norm_kernel[grid](probs, s, v, BLOCK=BLOCK)
