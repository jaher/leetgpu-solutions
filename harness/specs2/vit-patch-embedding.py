# Phase-2 spec: vit-patch-embedding (LeetGPU #118, medium).
# Patch embed stem: token[b][n][d] = bias[d] + Σ_{c,i,j}
# images[b,c,py*P+i,px*P+j] * patch_weight[d,c,i,j]; output row 0 is
# cls_token + pos_embed[0], row n+1 is token[b][n] + pos_embed[n+1].
# fp64 reference, tol 1e-3. Cases: the statement example (hand-checked),
# B=1 C=1 tiny, P=1, C=4, H=W=1 (single pixel), D=1024 max, moderate
# perf-like shape.
import torch


def _reference(images, W, bias, cls, pos, out, B, C, H, Wd, P, D):
    gh, gw = H // P, Wd // P
    N = gh * gw
    img = images.double()
    w = W.double()                                     # (D, C, P, P)
    out = torch.zeros((B, N + 1, D), dtype=torch.float64, device=images.device)
    for b in range(B):
        # CLS row
        out[b, 0] = cls.double() + pos.double()[0]
        for py in range(gh):
            for px in range(gw):
                n = py * gw + px
                patch = img[b, :, py * P:(py + 1) * P, px * P:(px + 1) * P]
                # token[d] = bias[d] + Σ_c Σ_ij patch[c,i,j] * w[d,c,i,j]
                tok = torch.einsum("cij,dcij->d", patch, w) + bias.double()
                out[b, n + 1] = tok + pos.double()[n + 1]
    return out


def _case(images, W, bias, cls, pos, B, C, H, Wd, P, D):
    N = (H // P) * (Wd // P)
    out = torch.full((B, N + 1, D), 777.0, device="cuda")
    return (images, W, bias, cls, pos, out, B, C, H, Wd, P, D)


def cases():
    cases = []
    # statement example
    img = torch.arange(16, dtype=torch.float32, device="cuda").reshape(1, 1, 4, 4) + 1
    W = torch.zeros(2, 1, 2, 2, device="cuda")
    W[0, 0, 0, 0] = 1.0
    W[1, 0, 1, 1] = 1.0
    bias = torch.zeros(2, device="cuda")
    cls = torch.tensor([0.5, -0.5], device="cuda")
    pos = torch.tensor([[0., 0.], [1., -1.], [2., -2.], [3., -3.], [4., -4.]],
                       device="cuda")
    cases.append(_case(img, W, bias, cls, pos, 1, 1, 4, 4, 2, 2))
    g = torch.Generator(device="cuda").manual_seed(118)
    # tiny B=1 C=1 P=1 D=1
    B, C, H, Wd, P, D = 1, 1, 2, 2, 1, 1
    cases.append(_case(torch.rand(B, C, H, Wd, device="cuda", generator=g) * 2 - 1,
                       torch.rand(D, C, P, P, device="cuda", generator=g) * 2 - 1,
                       torch.rand(D, device="cuda", generator=g) * 2 - 1,
                       torch.rand(D, device="cuda", generator=g) * 2 - 1,
                       torch.rand(((H // P) * (Wd // P) + 1, D), device="cuda", generator=g) * 2 - 1,
                       B, C, H, Wd, P, D))
    # H=W=1: single pixel, N=1
    B, C, H, Wd, P, D = 2, 2, 1, 1, 1, 4
    cases.append(_case(torch.rand(B, C, H, Wd, device="cuda", generator=g) * 2 - 1,
                       torch.rand(D, C, P, P, device="cuda", generator=g) * 2 - 1,
                       torch.rand(D, device="cuda", generator=g) * 2 - 1,
                       torch.rand(D, device="cuda", generator=g) * 2 - 1,
                       torch.rand(2, D, device="cuda", generator=g) * 2 - 1,
                       B, C, H, Wd, P, D))
    # C=4, P=8, moderate
    B, C, H, Wd, P, D = 4, 4, 32, 32, 8, 32
    cases.append(_case(torch.rand(B, C, H, Wd, device="cuda", generator=g) * 2 - 1,
                       torch.rand(D, C, P, P, device="cuda", generator=g) * 2 - 1,
                       torch.rand(D, device="cuda", generator=g) * 2 - 1,
                       torch.rand(D, device="cuda", generator=g) * 2 - 1,
                       torch.rand(((H // P) * (Wd // P) + 1, D), device="cuda", generator=g) * 2 - 1,
                       B, C, H, Wd, P, D))
    # D=1024 max (small spatial)
    B, C, H, Wd, P, D = 2, 3, 16, 16, 8, 1024
    cases.append(_case(torch.rand(B, C, H, Wd, device="cuda", generator=g) * 2 - 1,
                       torch.rand(D, C, P, P, device="cuda", generator=g) * 2 - 1,
                       torch.rand(D, device="cuda", generator=g) * 2 - 1,
                       torch.rand(D, device="cuda", generator=g) * 2 - 1,
                       torch.rand(((H // P) * (Wd // P) + 1, D), device="cuda", generator=g) * 2 - 1,
                       B, C, H, Wd, P, D))
    # perf-like: B=4, C=3, H=W=64, P=16, D=192 (scaled down)
    B, C, H, Wd, P, D = 4, 3, 64, 64, 16, 192
    cases.append(_case(torch.rand(B, C, H, Wd, device="cuda", generator=g) * 2 - 1,
                       torch.rand(D, C, P, P, device="cuda", generator=g) * 2 - 1,
                       torch.rand(D, device="cuda", generator=g) * 2 - 1,
                       torch.rand(D, device="cuda", generator=g) * 2 - 1,
                       torch.rand(((H // P) * (Wd // P) + 1, D), device="cuda", generator=g) * 2 - 1,
                       B, C, H, Wd, P, D))
    return cases


def check(args):
    images, W, bias, cls, pos, out, B, C, H, Wd, P, D = args
    want = _reference(*args)
    got = out.double()
    ok = torch.allclose(got, want, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(got).any()
    return bool(ok)
