# Phase-2 spec: gated-attention (LeetGPU #147, hard).
# Causal MHA with per-head sigmoid gates: G = X @ W_g; head j =
# softmax(Q_j K_j^T/sqrt(dk) + causal) V_j; output_j = head_j * sigmoid(G_j).
# fp64 reference (mirrors the CUDA harness), tol 2e-3. Cases: the
# statement example (hand-checked), M=1, h=d_model (d_k=1), h=1
# (full-width head), moderate perf-like shape.
import torch


def _reference(Q, K, V, X, W_g, M, d_model, h):
    dk = d_model // h
    G = X.double() @ W_g.double()
    out = torch.zeros(M, d_model, dtype=torch.float64, device=Q.device)
    for j in range(h):
        sl = slice(j * dk, (j + 1) * dk)
        q = Q.double()[:, sl]
        k = K.double()[:, sl]
        v = V.double()[:, sl]
        sc = q @ k.t() / (dk ** 0.5)
        mask = torch.tril(torch.ones(M, M, dtype=torch.bool,
                                     device=Q.device))
        sc = sc.masked_fill(~mask, float("-inf"))
        head = torch.softmax(sc, dim=-1) @ v
        out[:, sl] = head * torch.sigmoid(G[:, sl])
    return out


def _case(Q, K, V, X, W_g, out, M, d_model, h):
    return (Q, K, V, X, W_g, out, M, d_model, h)


def cases():
    cases = []
    # statement example
    X = torch.tensor([[1., 0., 2., 1.], [0., 1., 1., 2.],
                      [2., 1., 0., 1.]], device="cuda")
    W_g = torch.tensor([[1., 0., -1., 0.], [0., 1., 0., -1.],
                        [1., 1., 0., 0.], [0., 0., 1., 1.]], device="cuda")
    Q = torch.tensor([[1., 2., 0., 1.], [0., 1., 2., 0.],
                      [1., 0., 1., 2.]], device="cuda")
    K = torch.tensor([[2., 0., 1., 1.], [1., 1., 0., 2.],
                      [0., 2., 1., 0.]], device="cuda")
    V = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.],
                      [9., 10., 11., 12.]], device="cuda")
    cases.append(_case(Q, K, V, X, W_g,
                       torch.full((3, 4), 777.0, device="cuda"), 3, 4, 2))
    g = torch.Generator(device="cuda").manual_seed(147)
    # M=1
    M, dm, h = 1, 8, 2
    cases.append(_case(torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(dm, dm, device="cuda", generator=g) * 0.5,
                       torch.full((M, dm), 777.0, device="cuda"), M, dm, h))
    # dk = 1 (h = d_model)
    M, dm, h = 4, 4, 4
    cases.append(_case(torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(dm, dm, device="cuda", generator=g) * 0.5,
                       torch.full((M, dm), 777.0, device="cuda"), M, dm, h))
    # h = 1 (single full-width head)
    M, dm, h = 8, 16, 1
    cases.append(_case(torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(dm, dm, device="cuda", generator=g) * 0.5,
                       torch.full((M, dm), 777.0, device="cuda"), M, dm, h))
    # moderate perf-like
    M, dm, h = 64, 128, 8
    cases.append(_case(torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(M, dm, device="cuda", generator=g),
                       torch.randn(dm, dm, device="cuda", generator=g) * 0.5,
                       torch.full((M, dm), 777.0, device="cuda"), M, dm, h))
    return cases


def check(args):
    Q, K, V, X, W_g, out, M, d_model, h = args
    want = _reference(Q, K, V, X, W_g, M, d_model, h)
    got = out.double()
    ok = torch.allclose(got, want, atol=2e-3, rtol=2e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
