# Phase-2 spec: split-kv-attention-reduction (LeetGPU #128, medium).
# Flash-decoding split merge: m_h = max_s lse[s,h];
# w_s = exp(lse - m); output[h,d] = Σ_s w_s·pout[s,h,d] / Σ_s w_s.
# fp64 reference, tol 1e-3. Cases: the statement example
# (hand-checked), S=1 (identity), one -inf lse (empty split),
# all -inf but one, extreme lse spread (±100), moderate shape.
import math
import torch


def _reference(partial_out, partial_lse, S, H, D):
    lse = partial_lse.double()                          # (S, H)
    m = lse.max(dim=0).values                           # (H,)
    w = torch.exp(lse - m[None, :])
    o = (w[:, :, None] * partial_out.double()).sum(dim=0)
    return o / w.sum(dim=0)[:, None]


def _case(partial_out, partial_lse, out, S, H, D):
    return (partial_out, partial_lse, out, S, H, D)


def cases():
    cases = []
    # statement example (head 1 lse = ln 3)
    pout = torch.stack([torch.tensor([[1., 2.], [4., 0.]]),
                        torch.tensor([[3., 4.], [0., 8.]])]).to("cuda")
    plse = torch.tensor([[0.0, math.log(3.0)], [0.0, 0.0]], device="cuda")
    cases.append(_case(pout, plse, torch.full((2, 2), 777.0, device="cuda"),
                       2, 2, 2))
    g = torch.Generator(device="cuda").manual_seed(128)
    # S=1: identity
    S, H, D = 1, 4, 8
    pout = torch.randn(S, H, D, device="cuda", generator=g)
    plse = torch.randn(S, H, device="cuda", generator=g)
    cases.append(_case(pout, plse, torch.full((H, D), 777.0, device="cuda"),
                       S, H, D))
    # one -inf lse (empty split)
    S, H, D = 4, 2, 4
    pout = torch.randn(S, H, D, device="cuda", generator=g)
    plse = torch.randn(S, H, device="cuda", generator=g)
    plse[2, :] = float("-inf")
    cases.append(_case(pout, plse, torch.full((H, D), 777.0, device="cuda"),
                       S, H, D))
    # all -inf but one
    plse2 = torch.full((S, H), float("-inf"), device="cuda")
    plse2[1, :] = 0.5
    cases.append(_case(pout, plse2, torch.full((H, D), 777.0, device="cuda"),
                       S, H, D))
    # extreme lse spread
    S, H, D = 8, 4, 16
    pout = torch.randn(S, H, D, device="cuda", generator=g)
    plse = torch.randn(S, H, device="cuda", generator=g) * 100
    cases.append(_case(pout, plse, torch.full((H, D), 777.0, device="cuda"),
                       S, H, D))
    # moderate
    S, H, D = 16, 8, 32
    pout = torch.randn(S, H, D, device="cuda", generator=g)
    plse = torch.randn(S, H, device="cuda", generator=g)
    cases.append(_case(pout, plse, torch.full((H, D), 777.0, device="cuda"),
                       S, H, D))
    return cases


def check(args):
    partial_out, partial_lse, out, S, H, D = args
    want = _reference(partial_out, partial_lse, S, H, D)
    got = out.double()
    ok = torch.allclose(got, want, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
