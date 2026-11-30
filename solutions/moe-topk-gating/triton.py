# MoE Top-K gating (LeetGPU #67) — Triton on the GB10 (sm_121).
# Per row of (M,E) logits: top-k descending with STABLE ties (lower
# index first), softmax over the k values. k-rounds argmax per row (the
# top-k #29 scheme applied per row — rows are independent so the grid
# is (M,)), masking by INDEX each round; softmax is a k-element
# exp/sum/normalize on the host per row (k <= 8 here, trivial cost).
import torch
import triton
import triton.language as tl


@triton.jit
def _row_maxval_kernel(x_ptr, part_ptr, e, col_mask_ptr, BLOCK: tl.constexpr):
    # one program per (row, block-of-e): max over unmasked columns
    row = tl.program_id(0)
    pb = tl.program_id(1)
    offs = pb * BLOCK + tl.arange(0, BLOCK)
    mask = offs < e
    v = tl.load(x_ptr + row * e + offs, mask=mask, other=float("-inf"))
    cm = tl.load(col_mask_ptr + row * e + offs, mask=mask, other=0)
    v = tl.where(cm == 0, float("-inf"), v)
    tl.store(part_ptr + (row * tl.num_programs(1)) + pb, tl.max(v))


@triton.jit
def _row_firstidx_kernel(x_ptr, val_ptr, part_ptr, e, col_mask_ptr,
                         BLOCK: tl.constexpr):
    # one program per (row, block): first index attaining the row max val
    row = tl.program_id(0)
    pb = tl.program_id(1)
    offs = pb * BLOCK + tl.arange(0, BLOCK)
    mask = offs < e
    v = tl.load(x_ptr + row * e + offs, mask=mask, other=float("-inf"))
    cm = tl.load(col_mask_ptr + row * e + offs, mask=mask, other=0)
    v = tl.where(cm == 0, float("-inf"), v)
    s = tl.load(val_ptr + row)
    idx = tl.min(tl.where(v == s, offs, e))
    tl.store(part_ptr + (row * tl.num_programs(1)) + pb, idx)


def solve(logits: torch.Tensor, topk_weights: torch.Tensor,
          topk_indices: torch.Tensor, m: int, e: int, k: int):
    dev = logits.device
    col_mask = torch.ones(m, e, device=dev, dtype=torch.int32)
    BLOCK = 1024
    nb = (e + BLOCK - 1) // BLOCK
    part_v = torch.empty(m, nb, device=dev, dtype=torch.float32)
    part_i = torch.empty(m, nb, device=dev, dtype=torch.int32)
    row_val = torch.empty(m, device=dev, dtype=torch.float32)
    idx_scratch = torch.empty(m, 1, device=dev, dtype=torch.long)
    for kk in range(k):
        _row_maxval_kernel[(m, nb)](logits, part_v, e, col_mask,
                                    BLOCK=BLOCK, num_warps=4)
        torch.max(part_v, dim=1, keepdim=True,
                  out=(row_val.view(m, 1), idx_scratch))
        _row_firstidx_kernel[(m, nb)](logits, row_val, part_i, e, col_mask,
                                      BLOCK=BLOCK, num_warps=4)
        # host fold of the per-block first-index candidates: the lowest
        # absolute column index attaining the row max (candidates hold
        # absolute column ids; e = no-candidate sentinel)
        cand = part_i
        best = torch.where(cand < e, cand, torch.full_like(cand, e))
        sel = best.min(dim=1).values
        topk_indices[:, kk] = sel.int()
        # mask exactly one occurrence: the selected index in the winning row
        col_mask.scatter_(1, sel.view(m, 1), 0)
        topk_weights[:, kk] = logits.gather(1, sel.view(m, 1)).view(m)
    # softmax over the k selected logits (fp32, stable)
    s = torch.softmax(topk_weights, dim=1)
    topk_weights.copy_(s)
