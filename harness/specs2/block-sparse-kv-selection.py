# Phase-2 spec: block-sparse-kv-selection (LeetGPU #119, hard).
# Decode-step block-sparse attention with query-aware KV selection:
#   block b of head h covers [b*bs, min((b+1)*bs, S));
#   kbar[h,b] = mean of K[h, t] over the block (tail partial averages
#     existing positions only); score = Q[h]·kbar[h,b] (unscaled);
#   keep the min(ns, nb) highest-scoring blocks, ties -> smaller index
#   (deterministic); softmax attention over the union of selected
#   positions with scale 1/sqrt(D).
# fp64 reference, tol 1e-3. Cases: the statement example
# (hand-checked), S=1, bs=S (one block), ns>=nb (dense), tail partial,
# ties (identical blocks), moderate perf-like shape.
import torch


def _reference(Q, K, V, H, S, D, bs, ns):
    nb = (S + bs - 1) // bs
    Qd = Q.double()
    Kd = K.double()
    Vd = V.double()
    out = torch.zeros(H, D, dtype=torch.float64, device=Q.device)
    for h in range(H):
        scores = torch.zeros(nb, dtype=torch.float64, device=Q.device)
        for b in range(nb):
            lo = b * bs
            hi = min((b + 1) * bs, S)
            kbar = Kd[h, lo:hi].mean(dim=0)
            scores[b] = Qd[h] @ kbar
        # top-keep with ties -> smaller index: stable argsort desc
        keep_n = min(ns, nb)
        order = torch.argsort(-scores, stable=True)[:keep_n]
        pos = []
        for b in order.tolist():
            lo = b * bs
            hi = min((b + 1) * bs, S)
            pos.extend(range(lo, hi))
        pos = torch.tensor(pos, device=Q.device)
        sc = (Kd[h, pos] @ Qd[h]) / (D ** 0.5)
        w = torch.softmax(sc, dim=0)
        out[h] = w @ Vd[h, pos]
    return out


def _case(Q, K, V, out, H, S, D, bs, ns):
    return (Q, K, V, out, H, S, D, bs, ns)


def cases():
    cases = []
    # statement example
    Q = torch.tensor([[1., 0.], [0., 1.]], device="cuda")
    K = torch.tensor([[[1., 0.], [1., 0.], [0., 1.], [0., 1.]],
                      [[1., 0.], [1., 0.], [0., 1.], [0., 1.]]], device="cuda")
    V = torch.tensor([[[1., 2.], [3., 4.], [5., 6.], [7., 8.]],
                      [[1., 2.], [3., 4.], [5., 6.], [7., 8.]]], device="cuda")
    cases.append(_case(Q, K, V, torch.full((2, 2), 777.0, device="cuda"),
                       2, 4, 2, 2, 1))
    g = torch.Generator(device="cuda").manual_seed(119)
    # S=1: one block, one position
    H, S, D, bs, ns = 2, 1, 8, 4, 1
    cases.append(_case(torch.randn(H, D, device="cuda", generator=g),
                       torch.randn(H, S, D, device="cuda", generator=g),
                       torch.randn(H, S, D, device="cuda", generator=g),
                       torch.full((H, D), 777.0, device="cuda"), H, S, D, bs, ns))
    # bs = S: single block
    H, S, D, bs, ns = 2, 8, 8, 8, 1
    cases.append(_case(torch.randn(H, D, device="cuda", generator=g),
                       torch.randn(H, S, D, device="cuda", generator=g),
                       torch.randn(H, S, D, device="cuda", generator=g),
                       torch.full((H, D), 777.0, device="cuda"), H, S, D, bs, ns))
    # ns >= nb: dense attention
    H, S, D, bs, ns = 4, 12, 16, 4, 8
    cases.append(_case(torch.randn(H, D, device="cuda", generator=g),
                       torch.randn(H, S, D, device="cuda", generator=g),
                       torch.randn(H, S, D, device="cuda", generator=g),
                       torch.full((H, D), 777.0, device="cuda"), H, S, D, bs, ns))
    # tail partial: S=10, bs=4 -> blocks [4,4,2]
    H, S, D, bs, ns = 2, 10, 8, 4, 2
    cases.append(_case(torch.randn(H, D, device="cuda", generator=g),
                       torch.randn(H, S, D, device="cuda", generator=g),
                       torch.randn(H, S, D, device="cuda", generator=g),
                       torch.full((H, D), 777.0, device="cuda"), H, S, D, bs, ns))
    # identical blocks (score ties -> smaller index)
    H, S, D, bs, ns = 1, 8, 4, 2, 2
    Kblk = torch.randn(1, 1, D, device="cuda", generator=g)
    Vblk = torch.randn(1, 1, D, device="cuda", generator=g)
    K = Kblk.expand(H, S, D).contiguous()
    V = Vblk.expand(H, S, D).contiguous()
    cases.append(_case(torch.randn(H, D, device="cuda", generator=g),
                       K, V, torch.full((H, D), 777.0, device="cuda"),
                       H, S, D, bs, ns))
    # moderate perf-like
    H, S, D, bs, ns = 8, 256, 64, 16, 4
    cases.append(_case(torch.randn(H, D, device="cuda", generator=g),
                       torch.randn(H, S, D, device="cuda", generator=g),
                       torch.randn(H, S, D, device="cuda", generator=g),
                       torch.full((H, D), 777.0, device="cuda"), H, S, D, bs, ns))
    return cases


def check(args):
    Q, K, V, out, H, S, D, bs, ns = args
    want = _reference(Q, K, V, H, S, D, bs, ns)
    got = out.double()
    ok = torch.allclose(got, want, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
