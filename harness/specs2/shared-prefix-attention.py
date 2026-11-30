# Phase-2 spec: shared-prefix-attention (LeetGPU #88, medium).
# Cascade attention: every sequence shares K/V prefix (H, P, D); query
# i of suffix attends to ALL prefix keys + suffix keys 0..i of its own
# sequence. scale 1/sqrt(D). fp32, fp64 ref (mirrors CUDA harness),
# tol atol=rtol=1e-4. prefix_len may be 0 (plain causal). Cases mirror
# the CUDA spec. Perf B=16 H=32 P=4096 L=256 D=128 (reduced).
import torch


def _reference(Q, Kp, Vp, Ks, Vs, B, H, P, L, D):
    scale = 1.0 / (D ** 0.5)
    out = torch.zeros(B, H, L, D, dtype=torch.float64, device="cuda")
    qd = Q.double()
    kpd = Kp.double()
    vpd = Vp.double()
    ksd = Ks.double()
    vsd = Vs.double()
    for b in range(B):
        for h in range(H):
            for i in range(L):
                nkeys = P + i + 1
                kp = kpd[h]                      # (P, D)
                ks = ksd[b, h, : i + 1]          # (i+1, D)
                k = torch.cat([kp, ks], 0)
                v = torch.cat([vpd[h], vsd[b, h, : i + 1]], 0)
                sc = (qd[b, h, i] @ k.t()) * scale
                p = torch.softmax(sc, dim=-1)
                out[b, h, i] = p @ v
    return out


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(88)
    specs = [  # (B, H, P, L, D, kind)
        (4, 2, 16, 1, 8, 0), (2, 2, 0, 5, 4, 0), (1, 1, 1, 3, 4, 0),
        (3, 2, 7, 6, 16, 1), (2, 4, 32, 32, 32, 0), (3, 3, 100, 30, 24, 2),
        (4, 4, 256, 64, 64, 0), (2, 2, 17, 128, 64, 0),
        (8, 8, 1024, 128, 128, 0),
    ]
    for B, H, P, L, D, kind in specs:
        q = torch.empty(B, H, L, D, device="cuda")
        ks = torch.empty(B, H, L, D, device="cuda")
        vs = torch.empty(B, H, L, D, device="cuda")
        kp = torch.empty(H, P, D, device="cuda") if P > 0 else \
            torch.zeros(H, 0, D, device="cuda")
        vp = torch.empty(H, P, D, device="cuda") if P > 0 else \
            torch.zeros(H, 0, D, device="cuda")
        if kind == 1:
            q.zero_(); ks.zero_(); vs.zero_()
            if P > 0:
                kp.zero_(); vp.zero_()
        elif kind == 2:
            q.uniform_(-2, 2, generator=g)
            ks.uniform_(-2, 2, generator=g)
            vs.uniform_(-2, 2, generator=g)
            if P > 0:
                kp.uniform_(-2, 2, generator=g)
                vp.uniform_(-2, 2, generator=g)
        else:
            q.normal_(generator=g)
            ks.normal_(generator=g)
            vs.normal_(generator=g)
            if P > 0:
                kp.normal_(generator=g)
                vp.normal_(generator=g)
        out = torch.full((B, H, L, D), 777.0, device="cuda")
        cases.append((q, kp, vp, ks, vs, out, B, H, P, L, D))
    # statement example: B=2 H=1 P=2 L=2 D=2 with fixed values
    kp = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], device="cuda")
    vp = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], device="cuda")
    q = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]],
                      [[[1.0, 1.0], [0.0, 0.0]]]], device="cuda")
    ks = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]],
                       [[[0.0, 1.0], [1.0, 0.0]]]], device="cuda")
    vs = torch.tensor([[[[5.0, 6.0], [7.0, 8.0]]],
                       [[[-1.0, -2.0], [0.0, 0.0]]]], device="cuda")
    out = torch.full((2, 1, 2, 2), 777.0, device="cuda")
    cases.append((q, kp, vp, ks, vs, out, 2, 1, 2, 2, 2))
    return cases


def check(args):
    Q, Kp, Vp, Ks, Vs, out, B, H, P, L, D = args
    ref = _reference(Q, Kp, Vp, Ks, Vs, B, H, P, L, D)
    return torch.allclose(out, ref.float(), atol=1e-4, rtol=1e-4)
