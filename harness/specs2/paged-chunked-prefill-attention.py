# Phase-2 spec: paged-chunked-prefill-attention (LeetGPU #145, hard).
# Mixed-batch chunked prefill over a paged KV cache with GQA. Query i
# of seq s (row cu_seqlens_q[s]+i) sits at position p = L - n + i and
# attends causally to tokens 0..p of its sequence's cache, reached
# through block_table[s, t // block_size] (scattered physical blocks;
# padding table entries and slots past context_lens hold garbage that
# must be ignored). KV head g = h // (Hq / Hkv); stable softmax over
# the causal prefix; scores ±100 need max subtraction. fp64 reference,
# tol 1e-3. Cases: the statement example (hand-checked), min decode,
# fresh prompt (q_len == ctx), GQA decode with partial trailing
# blocks, chunk after long prefix, zero-q rows with 9-filled garbage
# slots, big scores (q_scale 20), MHA bs=64, mixed vLLM batch,
# perf-like batch.
import torch


def _reference(Q, Kc, Vc, bt, cl, cu, ns, total_q, Hq, Hkv, d, bs, maxb):
    Qd = Q.double()
    Kd = Kc.double().view(-1)
    Vd = Vc.double().view(-1)
    scale = 1.0 / (d ** 0.5)
    out = torch.zeros(total_q, Hq, d, dtype=torch.float64, device=Q.device)
    for i in range(total_q):
        s = 0
        while s + 1 < ns and cu[s + 1] <= i:
            s += 1
        L = int(cl[s])
        n = int(cu[s + 1]) - int(cu[s])
        p = L - n + (i - int(cu[s]))
        for h in range(Hq):
            g = h // (Hq // Hkv)
            # gather the causal prefix keys/values via the block table
            idx = []
            for t in range(p + 1):
                blk = int(bt[s, t // bs])
                idx.append(int((blk * bs + (t % bs)) * (Hkv * d) + g * d))
            ki = torch.stack([Kd[o:o + d] for o in idx])       # (p+1, d)
            vi = torch.stack([Vd[o:o + d] for o in idx])
            sc = ki @ Qd[i, h] * scale
            w = torch.softmax(sc, dim=0)
            out[i, h] = w @ vi
    return out


def _gen(qlens, clens, Hq, Hkv, d, bs, g, q_scale=1.0, zero_q=False,
         fill9=False):
    ns = len(qlens)
    cu = torch.zeros(ns + 1, dtype=torch.int32, device="cuda")
    total_q = 0
    for s in range(ns):
        total_q += qlens[s]
        cu[s + 1] = total_q
    cl = torch.tensor(clens, dtype=torch.int32, device="cuda")
    needed = [(c + bs - 1) // bs for c in clens]
    maxb = max(needed)
    pool = sum(needed) + max(2, sum(needed) // 2)
    perm = torch.randperm(pool).tolist()  # scatter pattern is cosmetic
    bt = torch.zeros(ns, maxb, dtype=torch.int32, device="cuda")
    nxt = 0
    for s in range(ns):
        for j in range(needed[s]):
            bt[s, j] = perm[nxt + j]
        nxt += needed[s]
        for j in range(needed[s], maxb):
            bt[s, j] = perm[(nxt + j) % pool]
    Kc = torch.randn(pool, bs, Hkv, d, device="cuda", generator=g)
    Vc = torch.randn(pool, bs, Hkv, d, device="cuda", generator=g)
    if fill9:
        inuse = torch.zeros(pool, bs, Hkv, dtype=torch.bool, device="cuda")
        for s in range(ns):
            for t in range(clens[s]):
                blk = int(bt[s, t // bs])
                inuse[blk, t % bs] = True
        Kc = torch.where(inuse[..., None], Kc,
                         torch.full_like(Kc, 9.0))
        Vc = torch.where(inuse[..., None], Vc,
                         torch.full_like(Vc, 9.0))
    Q = torch.zeros(total_q, Hq, d, device="cuda")
    if not zero_q:
        Q = torch.randn(total_q, Hq, d, device="cuda", generator=g) * q_scale
    return Q, Kc, Vc, bt, cl, cu, ns, total_q, Hq, Hkv, d, bs, maxb


def _case(*a):
    # out goes at position 6 (signature: ..., cu_seqlens_q, output, ns, ...)
    out = torch.full((a[7], a[8], a[10]), 777.0, device="cuda")
    return a[:6] + (out,) + a[6:]


def cases():
    g = torch.Generator(device="cuda").manual_seed(145)
    cases = []
    # statement example (hand-checked: [[1.5,1.5],[1.5,1.5]] /
    # [[2,2],[1.6626,1.6626]])
    ns, total_q, Hq, Hkv, d, bs, maxb = 1, 2, 2, 1, 2, 2, 2
    bt = torch.tensor([[2, 0]], dtype=torch.int32, device="cuda")
    cl = torch.tensor([3], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    Kc = torch.full((3, bs, Hkv, d), 9.0, device="cuda")
    Vc = torch.full((3, bs, Hkv, d), 9.0, device="cuda")
    Kc[2, 0, 0] = torch.tensor([1., 0.], device="cuda")
    Kc[2, 1, 0] = torch.tensor([1., 0.], device="cuda")
    Kc[0, 0, 0] = torch.tensor([0., 1.], device="cuda")
    Vc[2, 0, 0] = torch.tensor([3., 0.], device="cuda")
    Vc[2, 1, 0] = torch.tensor([0., 3.], device="cuda")
    Vc[0, 0, 0] = torch.tensor([3., 3.], device="cuda")
    Q = torch.zeros(total_q, Hq, d, device="cuda")
    Q[0, 1] = torch.tensor([2., 0.], device="cuda")
    Q[1, 1] = torch.tensor([2., 0.], device="cuda")
    out = torch.full((total_q, Hq, d), 777.0, device="cuda")
    cases.append((Q, Kc, Vc, bt, cl, cu, out, ns, total_q, Hq, Hkv, d,
                  bs, maxb))
    # min: one decode token, one-token context, bs=1
    cases.append(_case(*_gen([1], [1], 1, 1, 4, 1, g)))
    # fresh prompt (q_len == ctx)
    cases.append(_case(*_gen([3], [3], 2, 2, 8, 4, g)))
    # pure decode GQA group 4, partial trailing blocks
    cases.append(_case(*_gen([1, 1, 1, 1], [1, 5, 17, 33], 8, 2, 16, 4, g)))
    # chunk after long prefix
    cases.append(_case(*_gen([4, 7], [64, 100], 4, 2, 32, 16, g)))
    # zero-q rows with garbage 9s past context
    cases.append(_case(*_gen([5, 3], [5, 30], 4, 1, 8, 8, g,
                             zero_q=True, fill9=True)))
    # big scores (±100), MQA
    cases.append(_case(*_gen([16, 1], [48, 255], 8, 1, 64, 16, g,
                             q_scale=20.0, fill9=True)))
    # MHA non-pow2, bs=64
    cases.append(_case(*_gen([30, 1, 100], [30, 1000, 255], 4, 4, 64, 64, g,
                             fill9=True)))
    # mixed vLLM-style batch
    cases.append(_case(*_gen([1, 128, 1, 63, 256, 1],
                             [2048, 128, 511, 777, 1300, 4096],
                             16, 4, 128, 16, g, fill9=True)))
    # perf-like batch (scaled: 2 prefill chunks + 6 decodes)
    cases.append(_case(*_gen([64, 64, 1, 1, 1, 1, 1, 1],
                             [64, 320, 128, 256, 384, 512, 640, 768],
                             8, 2, 64, 16, g)))
    return cases


def check(args):
    Q, Kc, Vc, bt, cl, cu, out, ns, total_q, Hq, Hkv, d, bs, maxb = args
    want = _reference(Q, Kc, Vc, bt, cl, cu, ns, total_q, Hq, Hkv, d, bs,
                      maxb)
    got = out.double()
    ok = torch.allclose(got, want, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
