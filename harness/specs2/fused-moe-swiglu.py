# Phase-2 spec: fused-moe-swiglu (LeetGPU #130, hard).
# Routed MoE expert layer: output[t] = Σ_k topk_weights[t,k] *
# (SiLU(x[t] @ W_gate[e]) ⊙ (x[t] @ W_up[e])) @ W_down[e], e =
# topk_ids[t,k]. Weights per expert: (H, I) gate/up (x @ W reads the
# row-major (H, I) buffer directly), (I, H) down. K ids of a token are
# distinct; some experts may get no tokens; weights are used exactly
# as given (can be negative / zero / unnormalized). Output accumulates
# over k. fp32 reference with 5e-3 + 5e-4·|ref| tolerance — the 3-GEMM
# chain at perf shape carries ~0.1-0.2 absolute fp32 noise vs fp64
# (the phase-1 lesson); the small cases still pin the math tightly.
# Cases: the statement example (hand-checked, SiLU(1)=0.7311), K=2
# small, empty expert, negative/zero weights, odd dims, perf shape.
import torch


def _reference(x, ids, ws, wg, wu, wdown, T, H, I, E, K):
    xd = x.double()
    ref = torch.zeros(T, H, dtype=torch.float64, device=x.device)
    for t in range(T):
        for k in range(K):
            e = int(ids[t, k])
            w = float(ws[t, k])
            g = xd[t] @ wg[e].double()          # (I,)
            u = xd[t] @ wu[e].double()
            hid = g / (1.0 + torch.exp(-g)) * u  # SiLU(g) * u
            ref[t] += w * (hid @ wdown[e].double())
    return ref


def _case(x, ids, ws, wg, wu, wdown, T, H, I, E, K):
    out = torch.full((T, H), 777.0, device="cuda")
    return (x, ids, ws, wg, wu, wdown, out, T, H, I, E, K)


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(130)
    # statement example (hand-checked: SiLU(1) = 0.7311)
    x = torch.tensor([[1., 0.], [0., 1.]], device="cuda")
    ids = torch.tensor([[0], [1]], dtype=torch.int32, device="cuda")
    ws = torch.tensor([[1.0], [0.5]], device="cuda")
    I2 = torch.eye(2, device="cuda")
    wg = torch.stack([I2, I2])                     # (E, H, I)
    wu = torch.stack([I2, 2 * I2])
    wdown = torch.stack([I2, I2])                  # (E, I, H)
    cases.append(_case(x, ids, ws, wg, wu, wdown, 2, 2, 2, 2, 1))
    # K=2 small
    T, H, I, E, K = 6, 8, 12, 4, 2
    x = torch.randn(T, H, device="cuda", generator=g)
    ws = torch.rand(T, K, device="cuda", generator=g) * 2 - 1
    ids = torch.stack([torch.arange(T) % E, (torch.arange(T) + 1) % E],
                      dim=1).to(torch.int32).cuda()
    wg = torch.randn(E, H, I, device="cuda", generator=g)
    wu = torch.randn(E, H, I, device="cuda", generator=g)
    wdown = torch.randn(E, I, H, device="cuda", generator=g)
    cases.append(_case(x, ids, ws, wg, wu, wdown, T, H, I, E, K))
    # empty expert (E-1 never used)
    T, H, I, E, K = 4, 6, 8, 4, 1
    x = torch.randn(T, H, device="cuda", generator=g)
    ws = torch.rand(T, K, device="cuda", generator=g) * 2 - 1
    ids = (torch.arange(T) % 3).view(T, 1).to(torch.int32).cuda()
    wg = torch.randn(E, H, I, device="cuda", generator=g)
    wu = torch.randn(E, H, I, device="cuda", generator=g)
    wdown = torch.randn(E, I, H, device="cuda", generator=g)
    cases.append(_case(x, ids, ws, wg, wu, wdown, T, H, I, E, K))
    # negative + zero weights
    T, H, I, E, K = 5, 4, 6, 3, 2
    x = torch.randn(T, H, device="cuda", generator=g)
    ws = torch.stack([-0.7 * torch.ones(T), torch.zeros(T)],
                     dim=1).cuda()
    ids = torch.stack([torch.arange(T) % E, (torch.arange(T) + 2) % E],
                      dim=1).to(torch.int32).cuda()
    wg = torch.randn(E, H, I, device="cuda", generator=g)
    wu = torch.randn(E, H, I, device="cuda", generator=g)
    wdown = torch.randn(E, I, H, device="cuda", generator=g)
    cases.append(_case(x, ids, ws, wg, wu, wdown, T, H, I, E, K))
    # odd dims
    T, H, I, E, K = 7, 17, 19, 5, 2
    x = torch.randn(T, H, device="cuda", generator=g)
    ws = torch.rand(T, K, device="cuda", generator=g) * 2 - 1
    ids = torch.stack([torch.arange(T) % E, (torch.arange(T) + 3) % E],
                      dim=1).to(torch.int32).cuda()
    wg = torch.randn(E, H, I, device="cuda", generator=g)
    wu = torch.randn(E, H, I, device="cuda", generator=g)
    wdown = torch.randn(E, I, H, device="cuda", generator=g)
    cases.append(_case(x, ids, ws, wg, wu, wdown, T, H, I, E, K))
    # perf shape
    T, H, I, E, K = 4096, 1024, 1408, 16, 2
    x = torch.randn(T, H, device="cuda", generator=g)
    ws = torch.rand(T, K, device="cuda", generator=g) * 2 - 1
    ids = torch.stack([torch.arange(T) % E, (torch.arange(T) + 7) % E],
                      dim=1).to(torch.int32).cuda()
    wg = torch.randn(E, H, I, device="cuda", generator=g)
    wu = torch.randn(E, H, I, device="cuda", generator=g)
    wdown = torch.randn(E, I, H, device="cuda", generator=g)
    cases.append(_case(x, ids, ws, wg, wu, wdown, T, H, I, E, K))
    return cases


def check(args):
    x, ids, ws, wg, wu, wdown, out, T, H, I, E, K = args
    want = _reference(x, ids, ws, wg, wu, wdown, T, H, I, E, K)
    got = out.double()
    ok = torch.allclose(got, want, atol=5e-3, rtol=5e-4) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
