# Phase-2 spec: dit-block (LeetGPU #116, hard).
# DiT block with adaLN-Zero: SiLU(c)@W_ada^T + b_ada -> six 512-slices
# (gamma_msa, alpha_msa, g_msa, gamma_mlp, alpha_mlp, g_mlp);
#   h  = LN(x)*(1+alpha_msa) + gamma_msa
#   x1 = x + g_msa * Attn(h)            (8 heads, bidirectional, d=64)
#   h2 = LN(x1)*(1+alpha_mlp) + gamma_mlp
#   out = x1 + g_mlp * GELU_tanh(MLP(h2))
# LN: eps=1e-6, NO learned affine. GELU tanh approx. Weights packed
# (out,in) row-major: W_ada@0, b_ada@1572864, W_qkv@1575936,
# b_qkv@2362368, W_o@2363904, b_o@2626048, W_fc1@2626560,
# b_fc1@3675136, W_fc2@3677184, b_fc2@4725760. Total 4,726,272.
# fp64 reference (mirrors the CUDA harness), tol 2e-3.
import torch


OFF_ADA_W, OFF_ADA_B = 0, 1572864
OFF_QKV_W, OFF_QKV_B = 1575936, 2362368
OFF_O_W, OFF_O_B = 2363904, 2626048
OFF_F1_W, OFF_F1_B = 2626560, 3675136
OFF_F2_W, OFF_F2_B = 3677184, 4725760
C = 512
NH, HD, F = 8, 64, 2048


def _ln(z, eps=1e-6):
    mu = z.mean(dim=-1, keepdim=True)
    var = ((z - mu) ** 2).mean(dim=-1, keepdim=True)
    return (z - mu) / torch.sqrt(var + eps)


def _gelu_tanh(z):
    return 0.5 * z * (1.0 + torch.tanh(0.7978845608028654 *
                                       (z + 0.044715 * z * z * z)))


def _reference(x, c, w, B, T):
    xd = x.double()
    cd = c.double()
    wd = w.double()
    Wada = wd[OFF_ADA_W:OFF_ADA_B].view(3072, C)
    bada = wd[OFF_ADA_B:OFF_QKV_W]
    mod = torch.nn.functional.silu(cd) @ Wada.t() + bada
    gam_a, alp_a, g_a = mod[:, 0:C], mod[:, C:2*C], mod[:, 2*C:3*C]
    gam_m, alp_m, g_m = mod[:, 3*C:4*C], mod[:, 4*C:5*C], mod[:, 5*C:6*C]
    # MSA
    h = _ln(xd) * (1.0 + alp_a[:, None, :]) + gam_a[:, None, :]
    Wqkv = wd[OFF_QKV_W:OFF_QKV_B].view(1536, C)
    bqkv = wd[OFF_QKV_B:OFF_O_W]
    qkv = h @ Wqkv.t() + bqkv
    qkv = qkv.view(B, T, 3, NH, HD)
    q = qkv[:, :, 0].permute(0, 2, 1, 3)               # (B, NH, T, HD)
    k = qkv[:, :, 1].permute(0, 2, 1, 3)
    v = qkv[:, :, 2].permute(0, 2, 1, 3)
    sc = q @ k.transpose(-1, -2) / (HD ** 0.5)
    attn = torch.softmax(sc, dim=-1) @ v               # (B, NH, T, HD)
    attn = attn.permute(0, 2, 1, 3).reshape(B, T, C)
    Wo = wd[OFF_O_W:OFF_O_B].view(C, C)
    bo = wd[OFF_O_B:OFF_F1_W]
    proj = attn @ Wo.t() + bo
    x1 = xd + g_a[:, None, :] * proj
    # MLP
    h2 = _ln(x1) * (1.0 + alp_m[:, None, :]) + gam_m[:, None, :]
    Wf1 = wd[OFF_F1_W:OFF_F1_B].view(F, C)
    bf1 = wd[OFF_F1_B:OFF_F2_W]
    f1 = _gelu_tanh(h2 @ Wf1.t() + bf1)
    Wf2 = wd[OFF_F2_W:OFF_F2_B].view(C, F)
    bf2 = wd[OFF_F2_B:]
    f2 = f1 @ Wf2.t() + bf2
    return x1 + g_m[:, None, :] * f2


def _case(x, c, w, out, B, T):
    return (x, c, w, out, B, T)


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(116)
    WT = 4726272
    # small: B=1, T=4 (statement example shape); weights drawn small so
    # the example is a real chain (the statement only gives shapes)
    B, T = 1, 4
    w = (torch.rand(WT, device="cuda", generator=g) * 0.1 - 0.05)
    # identity-ish W_qkv/W_o for hand-checkability: q=k=v=h path
    cases.append(_case(torch.rand(B, T, C, device="cuda", generator=g) * 2 - 1,
                       torch.rand(B, C, device="cuda", generator=g) * 4 - 2,
                       w, torch.full((B, T, C), 777.0, device="cuda"),
                       B, T))
    # B=1 T=1 edge
    B, T = 1, 1
    cases.append(_case(torch.rand(B, T, C, device="cuda", generator=g) * 2 - 1,
                       torch.rand(B, C, device="cuda", generator=g) * 4 - 2,
                       w, torch.full((B, T, C), 777.0, device="cuda"),
                       B, T))
    # moderate: B=2, T=64
    B, T = 2, 64
    w2 = (torch.rand(WT, device="cuda", generator=g) * 0.1 - 0.05)
    cases.append(_case(torch.rand(B, T, C, device="cuda", generator=g) * 2 - 1,
                       torch.rand(B, C, device="cuda", generator=g) * 4 - 2,
                       w2, torch.full((B, T, C), 777.0, device="cuda"),
                       B, T))
    return cases


def check(args):
    x, c, w, out, B, T = args
    want = _reference(x, c, w, B, T)
    got = out.double()
    ok = torch.allclose(got, want, atol=2e-3, rtol=2e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
