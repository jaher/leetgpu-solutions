# Phase-2 spec: fused-rope-causal-attention (LeetGPU #153, hard).
# Causal GQA with rotate-half RoPE fused: query i of head h (KV head
# g = h // (Hq/Hkv)) rotated with table row i, key j with row j;
# rope(x)_j = x_j c_{p,j} - x_{j+m} s_{p,j},
# rope(x)_{j+m} = x_{j+m} c_{p,j} + x_j s_{p,j} (m = d/2); scores
# softmaxed over the causal prefix 0..i, values NOT rotated. Inputs
# must not be modified. fp64 reference, tol 1e-5. Cases: the statement
# example (hand-checked), single token, S=7 non-pow2, GQA 2/2,
# arbitrary angles (catches factoring shortcuts), GQA 8/2, d=34
# non-pow2, base 500k (Llama-3 style), S=2048, perf-like S=4096.
import math
import torch


def _make_tables(S, d, base=10000.0, device="cuda"):
    half = d // 2
    ang = torch.arange(S, dtype=torch.float64, device=device).unsqueeze(1) * \
        (base ** (-2.0 * torch.arange(half, dtype=torch.float64,
                                      device=device) / d)).unsqueeze(0)
    return torch.cos(ang).float(), torch.sin(ang).float()


def _reference(Q, K, V, cost, sint, Hq, Hkv, S, d):
    half = d // 2
    Qd = Q.double().view(Hq, S, d)
    Kd = K.double().view(Hkv, S, d)
    Vd = V.double().view(Hkv, S, d)
    cd = cost.double().view(S, half)
    sd = sint.double().view(S, half)
    scale = 1.0 / (d ** 0.5)

    def rope_all(X):                              # (H, S, d)
        x0, x1 = X[..., :half], X[..., half:]
        c = cd.unsqueeze(0)
        s = sd.unsqueeze(0)
        return torch.cat([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1)

    out = torch.zeros(Hq, S, d, dtype=torch.float64, device=Q.device)
    Qr_all = rope_all(Qd)
    Kr_all = rope_all(Kd)
    ii = torch.arange(S, device=Q.device).unsqueeze(1)
    jj = torch.arange(S, device=Q.device).unsqueeze(0)
    mask = (jj > ii)
    for h in range(Hq):
        g = h // (Hq // Hkv)
        sc = (Qr_all[h] @ Kr_all[g].T) * scale
        sc = sc.masked_fill(mask, float('-inf'))
        w = torch.softmax(sc, dim=1)
        out[h] = w @ Vd[g]
    return out


_pre = []


def _case(Q, K, V, cost, sint, Hq, Hkv, S, d):
    # inputs must not be modified: snapshot Q/K before solve runs
    _pre.append((Q.clone(), K.clone()))
    out = torch.full((Hq, S, d), 777.0, device="cuda")
    return (Q, K, V, cost, sint, out, Hq, Hkv, S, d)


def _gen(Hq, Hkv, S, d, qkr, g):
    Q = (torch.rand(Hq, S, d, device="cuda", generator=g) * 2 - 1) * qkr
    K = (torch.rand(Hkv, S, d, device="cuda", generator=g) * 2 - 1) * qkr
    V = (torch.rand(Hkv, S, d, device="cuda", generator=g) * 2 - 1)
    return Q, K, V


def cases():
    g = torch.Generator(device="cuda").manual_seed(153)
    cases = []
    # statement example (90 deg per position on pair 0)
    Q = torch.tensor([[1., 0., 0., 1.]] * 3, device="cuda")
    K = Q.clone()
    V = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.],
                      [0., 0., 1., 0.]], device="cuda")
    cost = torch.tensor([[1., 1.], [0., 1.], [-1., 1.]], device="cuda")
    sint = torch.tensor([[0., 0.], [1., 0.], [0., 0.]], device="cuda")
    cases.append(_case(Q, K, V, cost, sint, 1, 1, 3, 4))
    # single token: output = V row whatever the rotation
    Q = torch.tensor([[1., -2., 0.5, 3.], [-1., 0., 2., -0.5]],
                     device="cuda")
    K = torch.tensor([[0.5, 1., -1., 2.]], device="cuda")
    V = torch.tensor([[3., -2., 1., 0.5]], device="cuda")
    c0, s0 = _make_tables(1, 4)
    cases.append(_case(Q, K, V, c0, s0, 2, 1, 1, 4))
    # S=7 non-pow2
    Q, K, V = _gen(1, 1, 7, 4, 2.0, g)
    c, s = _make_tables(7, 4)
    cases.append(_case(Q, K, V, c, s, 1, 1, 7, 4))
    # GQA 2/2, S=32, d=16
    Q, K, V = _gen(2, 2, 32, 16, 2.0, g)
    c, s = _make_tables(32, 16)
    cases.append(_case(Q, K, V, c, s, 2, 2, 32, 16))
    # arbitrary angles (catches factoring shortcuts)
    Q, K, V = _gen(2, 1, 64, 32, 3.0, g)
    ang = (torch.rand(64, 16, device="cuda", generator=g) * 2 - 1) * math.pi
    cases.append(_case(Q, K, V, torch.cos(ang).float(),
                       torch.sin(ang).float(), 2, 1, 64, 32))
    # GQA 8/2
    Q, K, V = _gen(8, 2, 64, 16, 2.0, g)
    c, s = _make_tables(64, 16)
    cases.append(_case(Q, K, V, c, s, 8, 2, 64, 16))
    # MHA non-pow2 d=34
    Q, K, V = _gen(4, 4, 255, 34, 2.0, g)
    c, s = _make_tables(255, 34)
    cases.append(_case(Q, K, V, c, s, 4, 4, 255, 34))
    # multi-query S=1000 d=128 base 500k (Llama-3 style)
    Q, K, V = _gen(8, 1, 1000, 128, 1.0, g)
    c, s = _make_tables(1000, 128, base=500000.0)
    cases.append(_case(Q, K, V, c, s, 8, 1, 1000, 128))
    # realistic S=2048
    Q, K, V = _gen(16, 4, 2048, 64, 1.0, g)
    c, s = _make_tables(2048, 64)
    cases.append(_case(Q, K, V, c, s, 16, 4, 2048, 64))
    # perf-like S=4096 (scaled heads)
    Q, K, V = _gen(8, 2, 4096, 64, 1.0, g)
    c, s = _make_tables(4096, 64)
    cases.append(_case(Q, K, V, c, s, 8, 2, 4096, 64))
    return cases


def check(args):
    Q, K, V, cost, sint, out, Hq, Hkv, S, d = args
    Q0, K0 = _pre.pop(0)
    want = _reference(Q0, K0, V, cost, sint, Hq, Hkv, S, d)
    got = out.double()
    ok = torch.allclose(got, want, atol=1e-5, rtol=1e-5) and \
        not torch.isnan(got).any() and not (got == 777.0).any() and \
        bool((Q == Q0).all()) and bool((K == K0).all())
    return bool(ok)
