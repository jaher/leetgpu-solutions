# Phase-2 spec: fused-qkv-rope-kv-cache-update (LeetGPU #115, medium).
# Decode-step fused QKV projection + rotate-half RoPE + KV-cache write.
#   qkv = x @ W_qkv                      (B, (Hq + 2 Hkv) * D)
#   q = qkv[:, :Hq*D].view(B, Hq, D); k = next Hkv*D; v = last Hkv*D
#   RoPE(t)_j       = t_j c_j - t_{j+D/2} s_j
#   RoPE(t)_{j+D/2} = t_{j+D/2} c_j + t_j s_j     (row p = positions[b])
#   Q_out[b,hq,:] = RoPE(q); K_cache[b,h,pos] = RoPE(k); V_cache[b,h,pos] = v
# Every other cache slot keeps its entry value (caches are inputs here —
# prefilled with sentinel-free random values; the check compares the
# WHOLE cache so both the written slot and the preserved slots matter).
# fp64 reference, tol 1e-3. Cases: the statement example (hand-checked),
# B=1 GQA 2:1 edge, MHA Hq=Hkv with D=2 minimal, GQA 8:1 moderate,
# duplicate positions across batches.
import torch


def _reference(x, W_qkv, cs, positions, Kc, Vc, B, dm, Hq, Hkv, D, S_max):
    qkv = x.double() @ W_qkv.double()                    # (B, N)
    N = (Hq + 2 * Hkv) * D
    q = qkv[:, :Hq * D].view(B, Hq, D)
    k = qkv[:, Hq * D:(Hq + Hkv) * D].view(B, Hkv, D)
    v = qkv[:, (Hq + Hkv) * D:N].view(B, Hkv, D)
    half = D // 2
    p = positions.long()
    c = cs.double()[p, :half]                            # (B, half)
    s = cs.double()[p, half:]

    def rope(t):                                         # (B, H, D)
        t1 = t[..., :half]
        t2 = t[..., half:]
        o1 = t1 * c[:, None, :] - t2 * s[:, None, :]
        o2 = t2 * c[:, None, :] + t1 * s[:, None, :]
        return torch.cat([o1, o2], dim=-1)

    Qo = rope(q)
    Kr = rope(k)
    Kc2 = Kc.double().clone()
    Vc2 = Vc.double().clone()
    for b in range(B):
        Kc2[b, :, p[b], :] = Kr[b]
        Vc2[b, :, p[b], :] = v[b]
    return Qo, Kc2, Vc2


# cache snapshots taken BEFORE solve runs (solve mutates Kc/Vc in
# place); check() pops them in case order
_pre = []


def _case(x, W_qkv, cs, positions, Kc, Vc, B, dm, Hq, Hkv, D, S_max):
    Q_out = torch.full((B, Hq, D), 777.0, device="cuda")
    _pre.append((Kc.clone(), Vc.clone()))
    return (x, W_qkv, cs, positions, Kc, Vc, Q_out, B, dm, Hq, Hkv, D, S_max)


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(115)
    # statement example: B=1, d_model=2, Hq=Hkv=1, D=2, S_max=2, pos=1
    x = torch.tensor([[1.0, 0.0]], device="cuda")
    W = torch.tensor([[1., 0., 0., 1., 1., 1.],
                      [0., 1., 1., 0., 2., 2.]], device="cuda")
    cs = torch.tensor([[1.0, 0.0], [0.5403023, 0.8414710]], device="cuda")
    positions = torch.tensor([1], dtype=torch.int32, device="cuda")
    Kc = torch.zeros(1, 1, 2, 2, device="cuda")
    Vc = torch.zeros(1, 1, 2, 2, device="cuda")
    cases.append(_case(x, W, cs, positions, Kc, Vc, 1, 2, 1, 1, 2, 2))
    # B=1 edge, small GQA 2:1
    B, dm, Hq, Hkv, D, S = 1, 8, 4, 2, 4, 16
    x = torch.rand(B, dm, device="cuda", generator=g) * 2 - 1
    W = torch.rand(dm, (Hq + 2 * Hkv) * D, device="cuda", generator=g) * 2 - 1
    ang = torch.arange(S, device="cuda", dtype=torch.float64).float()
    cs = torch.cat([torch.cos(ang[:, None] * 0.1).expand(S, D // 2),
                    torch.sin(ang[:, None] * 0.1).expand(S, D // 2)],
                   dim=1).float().contiguous()
    positions = torch.randint(0, S, (B,), device="cuda", generator=g,
                              dtype=torch.int32)
    Kc = torch.rand(B, Hkv, S, D, device="cuda", generator=g) * 2 - 1
    Vc = torch.rand(B, Hkv, S, D, device="cuda", generator=g) * 2 - 1
    cases.append(_case(x, W, cs, positions, Kc, Vc, B, dm, Hq, Hkv, D, S))
    # MHA Hq=Hkv, D=2 minimal
    B, dm, Hq, Hkv, D, S = 4, 16, 4, 4, 2, 32
    x = torch.rand(B, dm, device="cuda", generator=g) * 2 - 1
    W = torch.rand(dm, (Hq + 2 * Hkv) * D, device="cuda", generator=g) * 2 - 1
    ang = torch.arange(S, device="cuda", dtype=torch.float64).float()
    cs = torch.cat([torch.cos(ang[:, None] * 0.05).expand(S, D // 2),
                    torch.sin(ang[:, None] * 0.05).expand(S, D // 2)],
                   dim=1).float().contiguous()
    positions = torch.randint(0, S, (B,), device="cuda", generator=g,
                              dtype=torch.int32)
    Kc = torch.rand(B, Hkv, S, D, device="cuda", generator=g) * 2 - 1
    Vc = torch.rand(B, Hkv, S, D, device="cuda", generator=g) * 2 - 1
    cases.append(_case(x, W, cs, positions, Kc, Vc, B, dm, Hq, Hkv, D, S))
    # GQA 8:1, moderate
    B, dm, Hq, Hkv, D, S = 8, 256, 16, 2, 64, 128
    x = torch.rand(B, dm, device="cuda", generator=g) * 2 - 1
    W = torch.rand(dm, (Hq + 2 * Hkv) * D, device="cuda", generator=g) * 2 - 1
    ang = torch.arange(S, device="cuda", dtype=torch.float64).float()
    cs = torch.cat([torch.cos(ang[:, None] * 0.02).expand(S, D // 2),
                    torch.sin(ang[:, None] * 0.02).expand(S, D // 2)],
                   dim=1).float().contiguous()
    positions = torch.randint(0, S, (B,), device="cuda", generator=g,
                              dtype=torch.int32)
    Kc = torch.rand(B, Hkv, S, D, device="cuda", generator=g) * 2 - 1
    Vc = torch.rand(B, Hkv, S, D, device="cuda", generator=g) * 2 - 1
    cases.append(_case(x, W, cs, positions, Kc, Vc, B, dm, Hq, Hkv, D, S))
    # duplicate positions across batches (per-b cache slots, still legal)
    B, dm, Hq, Hkv, D, S = 16, 128, 8, 2, 32, 64
    x = torch.rand(B, dm, device="cuda", generator=g) * 2 - 1
    W = torch.rand(dm, (Hq + 2 * Hkv) * D, device="cuda", generator=g) * 2 - 1
    ang = torch.arange(S, device="cuda", dtype=torch.float64).float()
    cs = torch.cat([torch.cos(ang[:, None] * 0.03).expand(S, D // 2),
                    torch.sin(ang[:, None] * 0.03).expand(S, D // 2)],
                   dim=1).float().contiguous()
    positions = torch.full((B,), 7, device="cuda", dtype=torch.int32)
    Kc = torch.rand(B, Hkv, S, D, device="cuda", generator=g) * 2 - 1
    Vc = torch.rand(B, Hkv, S, D, device="cuda", generator=g) * 2 - 1
    cases.append(_case(x, W, cs, positions, Kc, Vc, B, dm, Hq, Hkv, D, S))
    return cases


def check(args):
    x, W_qkv, cs, positions, Kc, Vc, Q_out, B, dm, Hq, Hkv, D, S_max = args
    Kc_pre, Vc_pre = _pre.pop(0)
    Qo, Kc2, Vc2 = _reference(x, W_qkv, cs, positions, Kc_pre, Vc_pre,
                              B, dm, Hq, Hkv, D, S_max)
    ok = torch.allclose(Q_out.double(), Qo, atol=1e-3, rtol=1e-3) and \
        torch.allclose(Kc.double(), Kc2, atol=1e-3, rtol=1e-3) and \
        torch.allclose(Vc.double(), Vc2, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(Q_out.double()).any()
    return bool(ok)
