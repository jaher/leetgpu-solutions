# Phase-2 spec: multi-scale-deformable-attention (LeetGPU #123, hard).
# Deformable DETTR-style attention: per (q, h, l, p) sample the level's
# flat value rows at the normalized location with bilinear interp
# (half-pixel, zero padding outside), weight by attn_weight as given.
# fp64 reference, tol 1e-3. Cases: the statement example
# (hand-checked), single level/point, out-of-range locations (zero
# corners), exact pixel centers (dx=dy=0), moderate perf-like shape.
import torch


def _reference(value, shapes, loc, w, Q, H, D, L, P):
    vd = value.double()
    out = torch.zeros(Q, H, D, dtype=torch.float64, device=value.device)
    starts = [0]
    for l in range(L):
        starts.append(starts[-1] + int(shapes[l, 0]) * int(shapes[l, 1]))
    for q in range(Q):
        for h in range(H):
            acc = torch.zeros(D, dtype=torch.float64, device=value.device)
            for l in range(L):
                Hl, Wl = int(shapes[l, 0]), int(shapes[l, 1])
                for p in range(P):
                    lx = loc[q, h, l, p, 0].double()
                    ly = loc[q, h, l, p, 1].double()
                    x = lx * Wl - 0.5
                    y = ly * Hl - 0.5
                    x0 = torch.floor(x)
                    y0 = torch.floor(y)
                    dx = x - x0
                    dy = y - y0
                    s = torch.zeros(D, dtype=torch.float64,
                                    device=value.device)
                    for i in range(2):
                        for j in range(2):
                            r = int(y0) + i
                            c = int(x0) + j
                            if 0 <= r < Hl and 0 <= c < Wl:
                                wy = dy if i == 1 else (1 - dy)
                                wx = dx if j == 1 else (1 - dx)
                                s += wy * wx * vd[starts[l] + r * Wl + c, h]
                    acc += w[q, h, l, p].double() * s
            out[q, h] = acc
    return out


def _case(value, shapes, loc, w, out, Q, H, D, L, P):
    return (value, shapes, loc, w, out, Q, H, D, L, P)


def cases():
    cases = []
    # statement example
    value = torch.tensor([1., 2., 3., 4., 10.], device="cuda") \
        .view(5, 1, 1)
    shapes = torch.tensor([[2, 2], [1, 1]], dtype=torch.int32, device="cuda")
    # (Q, H, L, P, 2) with Q=2, H=1, L=2, P=1
    loc = torch.zeros(2, 1, 2, 1, 2, device="cuda")
    loc[0, 0, 0, 0] = torch.tensor([0.5, 0.5], device="cuda")
    loc[0, 0, 1, 0] = torch.tensor([0.5, 0.5], device="cuda")
    loc[1, 0, 0, 0] = torch.tensor([1.0, 1.0], device="cuda")
    loc[1, 0, 1, 0] = torch.tensor([0.5, 0.5], device="cuda")
    w = torch.zeros(2, 1, 2, 1, device="cuda")
    w[0, 0, 0, 0] = 0.5
    w[0, 0, 1, 0] = 0.5
    w[1, 0, 0, 0] = 0.75
    w[1, 0, 1, 0] = 0.25
    cases.append(_case(value, shapes, loc, w,
                       torch.full((2, 1, 1), 777.0, device="cuda"),
                       2, 1, 1, 2, 1))
    g = torch.Generator(device="cuda").manual_seed(123)
    # single level, single point, in-range
    Q, H, D, L, P = 2, 2, 4, 1, 1
    shapes = torch.tensor([[4, 4]], dtype=torch.int32, device="cuda")
    value = torch.randn(16, H, D, device="cuda", generator=g)
    loc = torch.rand(Q, H, L, P, 2, device="cuda", generator=g)
    w = torch.rand(Q, H, L, P, device="cuda", generator=g)
    cases.append(_case(value, shapes, loc, w,
                       torch.full((Q, H, D), 777.0, device="cuda"),
                       Q, H, D, L, P))
    # out-of-range locations ([-0.25, 1.25])
    loc = torch.rand(Q, H, L, P, 2, device="cuda", generator=g) * 1.5 - 0.25
    cases.append(_case(value, shapes, loc, w,
                       torch.full((Q, H, D), 777.0, device="cuda"),
                       Q, H, D, L, P))
    # exact pixel centers: loc = (c+0.5)/W
    Q, H, D, L, P = 4, 1, 2, 2, 2
    shapes = torch.tensor([[2, 3], [1, 1]], dtype=torch.int32, device="cuda")
    value = torch.randn(7, H, D, device="cuda", generator=g)
    loc = torch.zeros(Q, H, L, P, 2, device="cuda")
    loc[:, :, 0, 0, 0] = 0.5 / 3      # level 0 center of col 0
    loc[:, :, 0, 0, 1] = 0.5 / 2
    loc[:, :, 0, 1, 0] = 0.5          # level 1 single pixel center
    loc[:, :, 0, 1, 1] = 0.5
    loc[:, :, 1, 0, 0] = 2.5 / 3
    loc[:, :, 1, 0, 1] = 1.5 / 2
    loc[:, :, 1, 1, 0] = 0.5
    loc[:, :, 1, 1, 1] = 0.5
    w = torch.rand(Q, H, L, P, device="cuda", generator=g)
    cases.append(_case(value, shapes, loc, w,
                       torch.full((Q, H, D), 777.0, device="cuda"),
                       Q, H, D, L, P))
    # moderate perf-like
    Q, H, D, L, P = 16, 4, 8, 3, 4
    shapes = torch.tensor([[8, 8], [4, 4], [2, 2]], dtype=torch.int32,
                          device="cuda")
    total = 64 + 16 + 4
    value = torch.randn(total, H, D, device="cuda", generator=g)
    loc = torch.rand(Q, H, L, P, 2, device="cuda", generator=g) * 1.5 - 0.25
    w = torch.rand(Q, H, L, P, device="cuda", generator=g) * 2 - 1
    cases.append(_case(value, shapes, loc, w,
                       torch.full((Q, H, D), 777.0, device="cuda"),
                       Q, H, D, L, P))
    return cases


def check(args):
    value, shapes, loc, w, out, Q, H, D, L, P = args
    want = _reference(value, shapes, loc, w, Q, H, D, L, P)
    got = out.double()
    ok = torch.allclose(got, want, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
