# Block-Sparse KV Selection Attention (LeetGPU #119, hard) — Triton.
# Three kernels (fp64 accumulation, fp32 I/O):
#   _pool_kernel[(H, nb)]: kbar[h, b] = mean of K[h, block] (tail
#     partial averages existing positions) — thread per block, fp64
#     fold over block positions.
#   _sel_kernel[(H, 1)]: scores = Q·kbar (unscaled), keep the top
#     min(ns, nb) blocks with ties -> smaller index via insertion into
#     a (max 256-wide) selected bitmap: sel[h, b] = 1.
#     Rank rule: block b kept iff #{b' : score_b' > score_b} + #{b' <
#     b : score_b' == score_b} < keep_n (exact stable top-k without
#     materializing an argsort).
#   _attn_kernel[(H,)]: softmax over ALL positions t where sel[h, t //
#     bs] == 1 — single pass max + second pass z/acc (fp64).
import torch
import triton
import triton.language as tl


@triton.jit
def _pool_kernel(k_ptr, q_ptr, kbar_ptr, cnt_ptr, S, D, bs, nb,
                 BLOCK_D: tl.constexpr):
    h = tl.program_id(0)
    b = tl.program_id(1)
    lo = b * bs
    hi = lo + bs
    if hi > S:
        hi = S
    offs_d = tl.arange(0, BLOCK_D)
    dm = offs_d < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float64)
    for t0 in range(lo, hi):
        tv = tl.load(k_ptr + (h * S + t0) * D + offs_d, mask=dm,
                     other=0.0).to(tl.float64)
        acc += tv
    cnt = hi - lo
    tl.store(cnt_ptr + b, cnt.to(tl.float32))
    tl.store(kbar_ptr + (h * nb + b) * D + offs_d,
             (acc / cnt).to(tl.float32), mask=dm)


@triton.jit
def _sel_kernel(q_ptr, kbar_ptr, sel_ptr, cnt_ptr, nb, D, bs, ns,
                BLOCK_NB: tl.constexpr):
    h = tl.program_id(0)
    offs_b = tl.arange(0, BLOCK_NB)
    bm = offs_b < nb
    offs_d = tl.arange(0, 128)
    dm = offs_d < D
    q = tl.load(q_ptr + h * D + offs_d, mask=dm, other=0.0).to(tl.float64)
    kbar = tl.load(kbar_ptr + (h * nb + offs_b[:, None]) * D + offs_d[None, :],
                   mask=bm[:, None] & dm[None, :], other=0.0).to(tl.float64)
    sc = tl.sum(kbar * q[None, :], axis=1)          # unscaled
    sc = tl.where(bm, sc, -1e30)
    keep_n = min(ns, nb)
    # stable top-k rank: #{b': sc_b' > sc_b} + #{b' < b : sc_b' == sc_b}
    gt = tl.sum(tl.where(bm & (sc[None, :] > sc[:, None]), 1, 0), axis=1)
    eq_lt = tl.sum(tl.where((offs_b[None, :] < offs_b[:, None]) &
                            (sc[None, :] == sc[:, None]), 1, 0), axis=1)
    rank = gt + eq_lt
    tl.store(sel_ptr + h * nb + offs_b, (rank < keep_n).to(tl.int32),
             mask=bm)


@triton.jit
def _attn_kernel(k_ptr, v_ptr, q_ptr, sel_ptr, o_ptr, S, D, bs, nb,
                 BLOCK_D: tl.constexpr):
    h = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    dm = offs_d < D
    q = tl.load(q_ptr + h * D + offs_d, mask=dm, other=0.0).to(tl.float64)
    # pass 1: max over selected positions
    mx = tl.full((), -1e30, dtype=tl.float64)
    for t0 in range(0, S):
        b = t0 // bs
        sel = tl.load(sel_ptr + h * nb + b)
        if sel > 0:
            kv = tl.load(k_ptr + (h * S + t0) * D + offs_d, mask=dm,
                         other=0.0).to(tl.float64)
            sc = tl.sum(kv * q, axis=0) / tl.sqrt(D.to(tl.float64))
            if sc > mx:
                mx = sc
    # pass 2: z + acc
    z = tl.zeros((), dtype=tl.float64)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float64)
    for t0 in range(0, S):
        b = t0 // bs
        sel = tl.load(sel_ptr + h * nb + b)
        if sel > 0:
            kv = tl.load(k_ptr + (h * S + t0) * D + offs_d, mask=dm,
                         other=0.0).to(tl.float64)
            sc = tl.sum(kv * q, axis=0) / tl.sqrt(D.to(tl.float64))
            w = tl.exp(sc - mx)
            z += w
            vv = tl.load(v_ptr + (h * S + t0) * D + offs_d, mask=dm,
                         other=0.0).to(tl.float64)
            acc += w * vv
    tl.store(o_ptr + h * D + offs_d, (acc / z).to(tl.float32), mask=dm)


def solve(Q, K, V, output, num_heads, seq_len, head_dim, block_size,
          num_selected):
    H, S, D, bs = num_heads, seq_len, head_dim, block_size
    nb = (S + bs - 1) // bs
    dev = Q.device
    kbar = torch.empty(H, nb, D, dtype=torch.float32, device=dev)
    cnt = torch.empty(nb, dtype=torch.float32, device=dev)
    sel = torch.empty(H, nb, dtype=torch.int32, device=dev)
    BLOCK_D = 128
    _pool_kernel[(H, nb)](K, Q, kbar, cnt, S, D, bs, nb, BLOCK_D)
    _sel_kernel[(H,)](Q, kbar, sel, cnt, nb, D, bs, min(num_selected, nb),
                      256)
    _attn_kernel[(H,)](K, V, Q, sel, output, S, D, bs, nb, BLOCK_D)
