# Token embedding layer (LeetGPU #106) — Triton on the GB10 (sm_121).
# One program per (b, t) row: gathers the token/position rows (D-wide),
# computes mean/var via tl.sum over the row, normalizes, applies the
# gamma/beta affine, stores. D is runtime (up to 768); BLOCK >= D.
import torch
import triton
import triton.language as tl


@triton.jit
def _embnorm_kernel(tid_ptr, pid_ptr, te_ptr, pe_ptr, g_ptr, b_ptr, o_ptr,
                    T, D, eps,
                    BLOCK: tl.constexpr):
    row = tl.program_id(0)  # b * T + t
    b = row // T
    t = row % T
    tok = tl.load(tid_ptr + b * T + t)
    pos = tl.load(pid_ptr + t)
    dd = tl.arange(0, BLOCK)
    dmask = dd < D
    te = tl.load(te_ptr + tok * D + dd, mask=dmask, other=0.0)
    pe = tl.load(pe_ptr + pos * D + dd, mask=dmask, other=0.0)
    s = te + pe
    mean = tl.sum(s) / D
    diff = tl.where(dmask, s - mean, 0.0)
    var = tl.sum(diff * diff) / D
    inv = tl.rsqrt(var + eps)
    g = tl.load(g_ptr + dd, mask=dmask, other=0.0)
    bt = tl.load(b_ptr + dd, mask=dmask, other=0.0)
    tl.store(o_ptr + row * D + dd, diff * inv * g + bt, mask=dmask)


def solve(tok_ids, pos_ids, tok_e, pos_e, gamma, beta, out,
          b, t, v, p, d, eps):
    BLOCK = 1024
    while BLOCK < d:
        BLOCK *= 2
    _embnorm_kernel[(b * t,)](tok_ids, pos_ids, tok_e, pos_e, gamma, beta,
                              out, t, d, eps, BLOCK=BLOCK)
