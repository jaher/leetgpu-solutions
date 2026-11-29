# Row-wise argmax (LeetGPU #126) — Triton on the GB10 (sm_121).
# One program per row: V-chunked loop tracking (max, first-index) — a
# candidate replaces the max only if strictly greater (ties keep the
# earlier index). V is runtime (up to 128k).
import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_kernel(lg_ptr, o_ptr, V, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    m = float("-inf")
    idx = 0
    for v0 in range(0, V, BLOCK):
        cc = v0 + tl.arange(0, BLOCK)
        cmask = cc < V
        val = tl.load(lg_ptr + row * V + cc, mask=cmask, other=float("-inf"))
        bmax = tl.max(val)
        # first column index attaining bmax in this chunk
        bidx = tl.min(tl.where(val == bmax, cc, V))
        # strict-greater update keeps the FIRST index on ties
        upd = bmax > m
        if upd:
            m = bmax
            idx = bidx
    tl.store(o_ptr + row, idx)


def solve(logits: torch.Tensor, output: torch.Tensor, b: int, v: int):
    _argmax_kernel[(b,)](logits, output, v, BLOCK=1024)
