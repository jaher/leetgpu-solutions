# Phase-2 spec: speculative-tree-attention (LeetGPU #132, hard).
# Tree-decode verification attention: node i attends to the P context
# tokens plus its root-to-node ancestor chain A(i) (parents[i] < i or
# -1 = context-only). Stable softmax over the union. fp64 reference,
# tol 1e-3. Cases: the statement example (hand-checked), P=1 T=1,
# chain tree (parents = 0,1,2,...), star (all -1), moderate shape.
import torch


def _reference(Q, K_cache, V_cache, K_tree, V_tree, parents, T, P, H, D):
    Qd = Q.double().view(T, H, D)
    Kcd = K_cache.double().view(P, H, D)
    Vcd = V_cache.double().view(P, H, D)
    Ktd = K_tree.double().view(T, H, D)
    Vtd = V_tree.double().view(T, H, D)
    out = torch.zeros(T, H, D, dtype=torch.float64, device=Q.device)
    for i in range(T):
        # ancestor chain
        chain = [i]
        p = int(parents[i])
        while p >= 0:
            chain.append(p)
            p = int(parents[p])
        for h in range(H):
            keys = torch.cat([Kcd[:, h], Ktd[chain, h]], dim=0)
            vals = torch.cat([Vcd[:, h], Vtd[chain, h]], dim=0)
            sc = keys @ Qd[i, h] / (D ** 0.5)
            w = torch.softmax(sc, dim=0)
            out[i, h] = w @ vals
    return out


def _case(Q, Kc, Vc, Kt, Vt, parents, out, T, P, H, D):
    return (Q, Kc, Vc, Kt, Vt, parents, out, T, P, H, D)


def cases():
    cases = []
    # statement example
    Q = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], device="cuda")
    Kc = torch.tensor([[1., 0.]], device="cuda")
    Vc = torch.tensor([[1., 2.]], device="cuda")
    Kt = torch.tensor([[0., 1.], [1., 1.], [0., 0.]], device="cuda")
    Vt = torch.tensor([[3., 0.], [0., 3.], [2., 2.]], device="cuda")
    parents = torch.tensor([-1, 0, 0], dtype=torch.int32, device="cuda")
    cases.append(_case(Q, Kc, Vc, Kt, Vt, parents,
                       torch.full((3, 1, 2), 777.0, device="cuda"),
                       3, 1, 1, 2))
    g = torch.Generator(device="cuda").manual_seed(132)
    # P=1, T=1
    T, P, H, D = 1, 1, 2, 8
    cases.append(_case(torch.randn(T, H, D, device="cuda", generator=g),
                       torch.randn(P, H, D, device="cuda", generator=g),
                       torch.randn(P, H, D, device="cuda", generator=g),
                       torch.randn(T, H, D, device="cuda", generator=g),
                       torch.randn(T, H, D, device="cuda", generator=g),
                       torch.tensor([-1], dtype=torch.int32, device="cuda"),
                       torch.full((T, H, D), 777.0, device="cuda"),
                       T, P, H, D))
    # chain: parents = [-1, 0, 1, 2, ...]
    T, P, H, D = 8, 16, 4, 16
    parents = torch.arange(-1, T - 1, dtype=torch.int32, device="cuda")
    cases.append(_case(torch.randn(T, H, D, device="cuda", generator=g),
                       torch.randn(P, H, D, device="cuda", generator=g),
                       torch.randn(P, H, D, device="cuda", generator=g),
                       torch.randn(T, H, D, device="cuda", generator=g),
                       torch.randn(T, H, D, device="cuda", generator=g),
                       parents,
                       torch.full((T, H, D), 777.0, device="cuda"),
                       T, P, H, D))
    # star: all -1 (independent nodes)
    parents = torch.full((T,), -1, dtype=torch.int32, device="cuda")
    cases.append(_case(torch.randn(T, H, D, device="cuda", generator=g),
                       torch.randn(P, H, D, device="cuda", generator=g),
                       torch.randn(P, H, D, device="cuda", generator=g),
                       torch.randn(T, H, D, device="cuda", generator=g),
                       torch.randn(T, H, D, device="cuda", generator=g),
                       parents,
                       torch.full((T, H, D), 777.0, device="cuda"),
                       T, P, H, D))
    # large scores
    cases.append(_case(torch.randn(T, H, D, device="cuda", generator=g) * 5,
                       torch.randn(P, H, D, device="cuda", generator=g) * 5,
                       torch.randn(P, H, D, device="cuda", generator=g),
                       torch.randn(T, H, D, device="cuda", generator=g) * 5,
                       torch.randn(T, H, D, device="cuda", generator=g),
                       parents,
                       torch.full((T, H, D), 777.0, device="cuda"),
                       T, P, H, D))
    # moderate perf-like
    T, P, H, D = 16, 128, 8, 64
    parents = torch.tensor([-1 if i % 3 == 0 else (i - 1) // 2
                            for i in range(T)], dtype=torch.int32,
                           device="cuda")
    parents = torch.clamp(parents, -1, T - 1).to(torch.int32)
    cases.append(_case(torch.randn(T, H, D, device="cuda", generator=g),
                       torch.randn(P, H, D, device="cuda", generator=g),
                       torch.randn(P, H, D, device="cuda", generator=g),
                       torch.randn(T, H, D, device="cuda", generator=g),
                       torch.randn(T, H, D, device="cuda", generator=g),
                       parents,
                       torch.full((T, H, D), 777.0, device="cuda"),
                       T, P, H, D))
    return cases


def check(args):
    Q, Kc, Vc, Kt, Vt, parents, out, T, P, H, D = args
    want = _reference(Q, Kc, Vc, Kt, Vt, parents, T, P, H, D)
    got = out.double()
    ok = torch.allclose(got, want, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
