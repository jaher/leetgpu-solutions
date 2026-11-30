# Phase-2 spec: softcapped-sliding-window-attention (LeetGPU #152,
# hard). Gemma-2-style local attention: query i of head h (KV head
# g = h // (Hq/Hkv)) attends to j in [max(0, i-w+1), i]; every score
# is squashed s = cap * tanh((Q·K) / (sqrt(d) * cap)) BEFORE the
# softmax; scale applied before the cap. fp64 reference, tol 1e-5
# (the platform's tight class for this kernel). Cases: the statement
# example (hand-checked), single token, w=1 (inclusive-window trap:
# output = V[h/2, i] exactly), w=3, w=4 cap=50, full-window causal,
# small cap with saturated scores, GQA mapping, non-pow2, MQA,
# perf-like shape (scaled S).
import torch


def _reference(Q, K, V, Hq, Hkv, S, d, w, cap):
    Qd = Q.double().view(Hq, S, d)
    Kd = K.double().view(Hkv, S, d)
    Vd = V.double().view(Hkv, S, d)
    scale = 1.0 / (d ** 0.5)
    out = torch.zeros(Hq, S, d, dtype=torch.float64, device=Q.device)
    for h in range(Hq):
        g = h // (Hq // Hkv)
        for i in range(S):
            lo = max(0, i - w + 1)
            q = Qd[h, i]
            sc = cap * torch.tanh((Kd[g, lo:i + 1] @ q) * scale / cap)
            ww = torch.softmax(sc, dim=0)
            out[h, i] = ww @ Vd[g, lo:i + 1]
    return out


def _case(Q, K, V, Hq, Hkv, S, d, w, cap):
    out = torch.full((Hq, S, d), 777.0, device="cuda")
    return (Q, K, V, out, Hq, Hkv, S, d, w, cap)


def _gen(Hq, Hkv, S, d, qkr, vr, g):
    Q = (torch.rand(Hq, S, d, device="cuda", generator=g) * 2 - 1) * qkr
    K = (torch.rand(Hkv, S, d, device="cuda", generator=g) * 2 - 1) * qkr
    V = (torch.rand(Hkv, S, d, device="cuda", generator=g) * 2 - 1) * vr
    return Q, K, V


def cases():
    g = torch.Generator(device="cuda").manual_seed(152)
    cases = []
    # statement example (hand-checked 12 values, cap=1, w=2)
    Q = torch.tensor([[2., 0.], [0., 2.], [2., 2.],
                      [-2., 0.], [0., -2.], [2., -2.]], device="cuda")
    K = torch.tensor([[1., 0.], [0., 1.], [1., -1.]], device="cuda")
    V = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device="cuda")
    cases.append(_case(Q, K, V, 2, 1, 3, 2, 2, 1.0))
    # single token, w=1: output = V row exactly
    Q = torch.tensor([[1., -2., 0.5, 3.],
                      [-1., 0., 2., -0.5]], device="cuda")
    K = torch.tensor([[0.5, 1., -1., 2.]], device="cuda")
    V = torch.tensor([[3., -2., 1., 0.5]], device="cuda")
    cases.append(_case(Q, K, V, 2, 1, 1, 4, 1, 5.0))
    # w=1: output = V[h/2, i] exactly (inclusive-window trap)
    cases.append(_case(*_gen(4, 2, 5, 8, 2.0, 1.0, g), 4, 2, 5, 8, 1, 10.0))
    # w=3 off-by-one trap, cap=30
    cases.append(_case(*_gen(2, 1, 9, 4, 2.0, 1.0, g), 2, 1, 9, 4, 3, 30.0))
    # w=4, cap=50 (cap ceiling)
    cases.append(_case(*_gen(2, 2, 12, 8, 2.0, 1.0, g), 2, 2, 12, 8, 4,
                       50.0))
    # window >= seq_len: plain causal softcapped
    cases.append(_case(*_gen(2, 2, 32, 16, 2.0, 1.0, g), 2, 2, 32, 16,
                       100, 20.0))
    # small cap (2) with big scores — saturation path
    cases.append(_case(*_gen(2, 1, 64, 32, 4.0, 1.0, g), 2, 1, 64, 32,
                       20, 2.0))
    # GQA mapping trap (8 query heads, 2 KV heads)
    cases.append(_case(*_gen(8, 2, 64, 16, 2.0, 1.0, g), 8, 2, 64, 16,
                       16, 10.0))
    # multi-head non-pow2 (S=255, w=37)
    cases.append(_case(*_gen(4, 4, 255, 32, 2.0, 1.0, g), 4, 4, 255, 32,
                       37, 15.0))
    # multi-query one KV head (tile tails)
    cases.append(_case(*_gen(4, 1, 333, 64, 2.0, 1.0, g), 4, 1, 333, 64,
                       100, 10.0))
    # perf-like shape (scaled: S=512, w=128, cap=10)
    cases.append(_case(*_gen(16, 4, 512, 64, 2.0, 1.0, g), 16, 4, 512,
                       64, 128, 10.0))
    return cases


def check(args):
    Q, K, V, out, Hq, Hkv, S, d, w, cap = args
    want = _reference(Q, K, V, Hq, Hkv, S, d, w, cap)
    got = out.double()
    ok = torch.allclose(got, want, atol=1e-5, rtol=1e-5) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
