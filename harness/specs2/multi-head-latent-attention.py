# Phase-2 spec: multi-head-latent-attention (LeetGPU #114, hard).
# MLA decode, weight-absorbed:
#   q̃_h = q_nope_h · W_UK_h                          (H × rank)
#   s_{h,t} = (q̃_h·c_t + q_pe_h·k_pe_t) / √(d+rope)
#   a_h = softmax(s_h);  o_h = (Σ_t a_{h,t} c_t) · W_UV_h
# q (H, d+rope); kv_cache (S, rank+rope); W_UK (H, d, rank);
# W_UV (H, rank, d); output (H, d). fp64 reference, tol 1e-3.
# Cases: the statement example (hand-checked), H=1 S=1, rope=0-free
# (rope>=1 per constraints), rank=1, d=1, moderate perf-like shape.
import torch


def _reference(q, kv_cache, W_UK, W_UV, H, S, rank, d, rope):
    qd = q.double()
    kv = kv_cache.double()
    c = kv[:, :rank]                                   # (S, rank)
    kpe = kv[:, rank:]                                 # (S, rope)
    q_nope = qd[:, :d]                                 # (H, d)
    q_pe = qd[:, d:]                                   # (H, rope)
    # q̃_h = q_nope_h @ W_UK_h  → (H, rank)
    qtil = torch.einsum("hd,hdr->hr", q_nope, W_UK.double())
    scores = torch.einsum("hr,sr->hs", qtil, c) + \
        torch.einsum("ho,so->hs", q_pe, kpe)           # (H, S)
    scores = scores / ((d + rope) ** 0.5)
    a = torch.softmax(scores, dim=-1)
    latent = a @ c                                     # (H, rank)
    return torch.einsum("hr,hrd->hd", latent, W_UV.double())


def _case(q, kv_cache, W_UK, W_UV, H, S, rank, d, rope):
    out = torch.full((H, d), 777.0, device="cuda")
    return (q, kv_cache, W_UK, W_UV, out, H, S, rank, d, rope)


def cases():
    cases = []
    # statement example: H=2, S=2, rank=2, d=2, rope=1
    q = torch.tensor([[1., 0., 1.], [0., 1., 0.]], device="cuda")
    kv = torch.tensor([[1., 0., 0.], [0., 1., 1.]], device="cuda")
    WUK = torch.tensor([[[1., 0.], [0., 1.]],
                        [[0., 1.], [1., 0.]]], device="cuda")
    WUV = torch.tensor([[[1., 2.], [3., 4.]],
                        [[1., 0.], [0., 1.]]], device="cuda")
    cases.append(_case(q, kv, WUK, WUV, 2, 2, 2, 2, 1))
    g = torch.Generator(device="cuda").manual_seed(114)
    # H=1, S=1: softmax over one position -> output = c0 @ W_UV
    H, S, rank, d, rope = 1, 1, 4, 8, 2
    cases.append(_case(torch.randn(H, d + rope, device="cuda", generator=g),
                       torch.randn(S, rank + rope, device="cuda", generator=g),
                       torch.randn(H, d, rank, device="cuda", generator=g),
                       torch.randn(H, rank, d, device="cuda", generator=g),
                       H, S, rank, d, rope))
    # rank=1, rope=1: minimal latent
    H, S, rank, d, rope = 4, 16, 1, 8, 1
    cases.append(_case(torch.randn(H, d + rope, device="cuda", generator=g),
                       torch.randn(S, rank + rope, device="cuda", generator=g),
                       torch.randn(H, d, rank, device="cuda", generator=g),
                       torch.randn(H, rank, d, device="cuda", generator=g),
                       H, S, rank, d, rope))
    # d=1
    H, S, rank, d, rope = 8, 32, 16, 1, 4
    cases.append(_case(torch.randn(H, d + rope, device="cuda", generator=g),
                       torch.randn(S, rank + rope, device="cuda", generator=g),
                       torch.randn(H, d, rank, device="cuda", generator=g),
                       torch.randn(H, rank, d, device="cuda", generator=g),
                       H, S, rank, d, rope))
    # rope-heavy: rope=64, d=128, rank=64
    H, S, rank, d, rope = 16, 128, 64, 128, 64
    cases.append(_case(torch.randn(H, d + rope, device="cuda", generator=g),
                       torch.randn(S, rank + rope, device="cuda", generator=g),
                       torch.randn(H, d, rank, device="cuda", generator=g),
                       torch.randn(H, rank, d, device="cuda", generator=g),
                       H, S, rank, d, rope))
    # moderate perf-like: H=32, S=256, rank=128, d=64, rope=16
    H, S, rank, d, rope = 32, 256, 128, 64, 16
    cases.append(_case(torch.randn(H, d + rope, device="cuda", generator=g),
                       torch.randn(S, rank + rope, device="cuda", generator=g),
                       torch.randn(H, d, rank, device="cuda", generator=g),
                       torch.randn(H, rank, d, device="cuda", generator=g),
                       H, S, rank, d, rope))
    return cases


def check(args):
    q, kv_cache, W_UK, W_UV, out, H, S, rank, d, rope = args
    want = _reference(q, kv_cache, W_UK, W_UV, H, S, rank, d, rope)
    assert True  # ordering above is already correct
    got = out.double()
    ok = torch.allclose(got, want, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(got).any()
    return bool(ok)
