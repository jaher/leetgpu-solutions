# Phase-2 spec: fused-linear-cross-entropy (LeetGPU #129, hard).
# Mean CE without materializing logits: z = X@W^T (N, V);
# loss = mean(logsumexp(z) - z[i, targets[i]]). Stable via row max.
# fp64 reference, tol 1e-3 (scalar output — the 777-prefill convention
# needs loss[0] written). Cases: the statement example
# (hand-checked), N=1, V=2 (min), large logits (±300), uniform rows,
# moderate perf-like shape.
import torch


def _reference(X, W, targets, N, D, V):
    xd = X.double()
    zd = xd @ W.double().t()
    lse = torch.logsumexp(zd, dim=1)
    tgt = targets.long()
    zt = zd[torch.arange(N, device=X.device), tgt]
    return ((lse - zt).sum() / N)


def _case(X, W, targets, loss, N, D, V):
    return (X, W, targets, loss, N, D, V)


def cases():
    cases = []
    # statement example
    X = torch.tensor([[1., 0.], [0., 2.]], device="cuda")
    W = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], device="cuda")
    targets = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    cases.append(_case(X, W, targets, torch.full((1,), 777.0, device="cuda"),
                       2, 2, 3))
    g = torch.Generator(device="cuda").manual_seed(129)
    # N=1
    N, D, V = 1, 8, 16
    cases.append(_case(torch.randn(N, D, device="cuda", generator=g),
                       torch.randn(V, D, device="cuda", generator=g),
                       torch.randint(0, V, (N,), device="cuda", generator=g,
                                     dtype=torch.int32),
                       torch.full((1,), 777.0, device="cuda"), N, D, V))
    # V=2 min
    N, D, V = 4, 8, 2
    cases.append(_case(torch.randn(N, D, device="cuda", generator=g),
                       torch.randn(V, D, device="cuda", generator=g),
                       torch.randint(0, V, (N,), device="cuda", generator=g,
                                     dtype=torch.int32),
                       torch.full((1,), 777.0, device="cuda"), N, D, V))
    # large logits (scaled X, W to reach ±300)
    N, D, V = 8, 16, 64
    cases.append(_case(torch.randn(N, D, device="cuda", generator=g) * 30,
                       torch.randn(V, D, device="cuda", generator=g) * 10,
                       torch.randint(0, V, (N,), device="cuda", generator=g,
                                     dtype=torch.int32),
                       torch.full((1,), 777.0, device="cuda"), N, D, V))
    # uniform rows: X row = 0 → logits 0 → loss = log V
    N, D, V = 4, 8, 32
    cases.append(_case(torch.zeros(N, D, device="cuda"),
                       torch.randn(V, D, device="cuda", generator=g),
                       torch.randint(0, V, (N,), device="cuda", generator=g,
                                     dtype=torch.int32),
                       torch.full((1,), 777.0, device="cuda"), N, D, V))
    # moderate perf-like
    N, D, V = 32, 64, 512
    cases.append(_case(torch.randn(N, D, device="cuda", generator=g),
                       torch.randn(V, D, device="cuda", generator=g),
                       torch.randint(0, V, (N,), device="cuda", generator=g,
                                     dtype=torch.int32),
                       torch.full((1,), 777.0, device="cuda"), N, D, V))
    return cases


def check(args):
    X, W, targets, loss, N, D, V = args
    want = _reference(X, W, targets, N, D, V)
    got = loss.double()
    ok = torch.allclose(got, want.view(1), atol=1e-3, rtol=1e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
