# Phase-2 spec: varlen-causal-attention (LeetGPU #102, medium).
# Packed varlen causal self-attention: Q/K/V (T, d), cu_seqlens (S+1)
# int32 marks sequence [cu[s], cu[s+1]). Token t (position p = t -
# cu[s]) attends to positions 0..p of ITS OWN sequence. Rowwise
# softmax over allowed keys. NOTE the CUDA reference divides by
# scale = sqrt(d) (not 1/sqrt(d)) — same thing. fp32, fp64 ref, tol
# atol=rtol=1e-4. Cases mirror the CUDA spec list. Perf T=8192 S=32
# d=64 (reduced here).
import torch


def _reference(q, k, v, cu, T, d, S):
    cul = cu.tolist()
    ref = torch.empty(T, d, dtype=torch.float64, device="cuda")
    scale = d ** 0.5
    for s in range(S):
        st, en = cul[s], cul[s + 1]
        L = en - st
        qs = q[st:en].double()
        ks = k[st:en].double()
        vs = v[st:en].double()
        sc = qs @ ks.t() / scale
        mask = torch.tril(torch.ones(L, L, dtype=torch.bool, device="cuda"))
        sc = sc.masked_fill(~mask, float("-inf"))
        p = torch.softmax(sc, dim=-1)
        ref[st:en] = p @ vs
    return ref


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(102)
    specs = [  # (lengths, d, kind)
        ([1], 4, 0), ([8], 16, 0),
        ([1] * 16, 8, 0), ([3, 5, 2, 4], 16, 0),
        ([16, 32, 8, 64], 32, 0), ([7, 13, 5, 30, 11], 64, 0),
        ([6, 10, 4], 16, 1), ([12, 20], 32, 2),
        ([128, 64, 192, 96, 32, 160, 48, 224], 64, 0),
        ([2, 2, 2, 2, 2, 2, 2, 2, 200], 64, 0),
    ]
    for lengths, d, kind in specs:
        T = sum(lengths)
        S = len(lengths)
        if kind == 1:
            q = torch.zeros(T, d, device="cuda")
            k = torch.zeros(T, d, device="cuda")
            v = torch.zeros(T, d, device="cuda")
        elif kind == 2:
            q = -torch.randn(T, d, device="cuda", generator=g)
            k = -torch.randn(T, d, device="cuda", generator=g)
            v = -torch.randn(T, d, device="cuda", generator=g)
        else:
            q = torch.randn(T, d, device="cuda", generator=g)
            k = torch.randn(T, d, device="cuda", generator=g)
            v = torch.randn(T, d, device="cuda", generator=g)
        cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0)),
                          dtype=torch.int32, device="cuda")
        out = torch.full((T, d), 777.0, device="cuda")
        cases.append((q, k, v, cu, out, T, d, S))
    return cases


def check(args):
    q, k, v, cu, out, T, d, S = args
    ref = _reference(q, k, v, cu, T, d, S)
    return torch.allclose(out, ref.float(), atol=1e-4, rtol=1e-4)
