# Phase-2 spec: multi-lora-batched-linear (LeetGPU #133, medium).
# Batched multi-adapter LoRA: y_t = x_t W + scale·(x_t A_a) B_a for
# a = adapter_ids[t] >= 0, else just x_t W. Tokens ungrouped.
# fp64 reference, tol 1e-3. Cases: the statement example
# (hand-checked), all -1, all same adapter, T=1, R=1, L=1, moderate
# perf-like shape.
import torch


def _reference(x, W, A, B, ids, scale, T, K, N, R, L):
    xd = x.double()
    Wd = W.double()
    y = xd @ Wd
    for t in range(T):
        a = int(ids[t])
        if a >= 0:
            y[t] += scale * ((xd[t] @ A[a].double()) @ B[a].double())
    return y


def _case(x, W, A, B, ids, y, scale, T, K, N, R, L):
    return (x, W, A, B, ids, y, float(scale), T, K, N, R, L)


def cases():
    cases = []
    # statement example: R=1, A (L, K, 1), B (L, 1, N)
    x = torch.tensor([[1., 2.], [3., 4.], [1., 1.]], device="cuda")
    W = torch.eye(2, device="cuda")
    A = torch.tensor([[[1.], [0.]], [[0.], [1.]]], device="cuda")
    B = torch.tensor([[[1., 1.]], [[1., -1.]]], device="cuda")
    ids = torch.tensor([0, 1, -1], dtype=torch.int32, device="cuda")
    cases.append(_case(x, W, A, B, ids,
                       torch.full((3, 2), 777.0, device="cuda"), 0.5,
                       3, 2, 2, 1, 2))
    g = torch.Generator(device="cuda").manual_seed(133)
    # all -1: pure base
    T, K, N, R, L = 4, 8, 8, 2, 2
    x = torch.randn(T, K, device="cuda", generator=g)
    W = torch.randn(K, N, device="cuda", generator=g)
    A = torch.randn(L, K, R, device="cuda", generator=g)
    B = torch.randn(L, R, N, device="cuda", generator=g)
    ids = torch.full((T,), -1, dtype=torch.int32, device="cuda")
    cases.append(_case(x, W, A, B, ids, torch.full((T, N), 777.0,
                       device="cuda"), 0.1, T, K, N, R, L))
    # all same adapter
    ids = torch.zeros(T, dtype=torch.int32, device="cuda")
    cases.append(_case(x, W, A, B, ids, torch.full((T, N), 777.0,
                       device="cuda"), 0.1, T, K, N, R, L))
    # T=1
    ids = torch.tensor([1], dtype=torch.int32, device="cuda")
    cases.append(_case(x[:1], W, A, B, ids, torch.full((1, N), 777.0,
                       device="cuda"), 0.1, 1, K, N, R, L))
    # moderate perf-like: T=64, K=64, N=64, R=4, L=4, mixed ids
    T, K, N, R, L = 64, 64, 64, 4, 4
    x = torch.randn(T, K, device="cuda", generator=g)
    W = torch.randn(K, N, device="cuda", generator=g)
    A = torch.randn(L, K, R, device="cuda", generator=g)
    B = torch.randn(L, R, N, device="cuda", generator=g)
    ids = torch.randint(-1, L, (T,), device="cuda", generator=g,
                        dtype=torch.int32)
    cases.append(_case(x, W, A, B, ids, torch.full((T, N), 777.0,
                       device="cuda"), 0.05, T, K, N, R, L))
    return cases


def check(args):
    x, W, A, B, ids, y, scale, T, K, N, R, L = args
    want = _reference(x, W, A, B, ids, scale, T, K, N, R, L)
    got = y.double()
    ok = torch.allclose(got, want, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
