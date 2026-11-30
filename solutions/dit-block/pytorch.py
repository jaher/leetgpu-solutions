# DiT block (LeetGPU #116, hard) — PyTorch.
# adaLN-Zero: SiLU(c)@W_ada^T + b_ada -> 6 modulation slices; LN(x)*
# (1+alpha_msa)+gamma_msa -> 8-head bidirectional attention -> x +
# g_msa*attn; LN*(1+alpha_mlp)+gamma_mlp -> MLP -> + g_mlp*mlp.
# LN: eps 1e-6, no affine. GELU tanh. Weights (out,in) row-major,
# packed per the statement offsets. fp64 chain, fp32 I/O.
import torch

OFF_ADA_W, OFF_ADA_B = 0, 1572864
OFF_QKV_W, OFF_QKV_B = 1575936, 2362368
OFF_O_W, OFF_O_B = 2363904, 2626048
OFF_F1_W, OFF_F1_B = 2626560, 3675136
OFF_F2_W, OFF_F2_B = 3677184, 4725760
C, NH, HD, F = 512, 8, 64, 2048


def _ln(z):
    mu = z.mean(dim=-1, keepdim=True)
    var = ((z - mu) ** 2).mean(dim=-1, keepdim=True)
    return (z - mu) / torch.sqrt(var + 1e-6)


def _gelu_tanh(z):
    return 0.5 * z * (1.0 + torch.tanh(0.7978845608028654 *
                                       (z + 0.044715 * z * z * z)))


def solve(x, c, weights, output, batch_size, seq_len):
    B, T = batch_size, seq_len
    wd = weights.double()
    cd = c.double()
    Wada = wd[OFF_ADA_W:OFF_ADA_B].view(3072, C)
    mod = torch.nn.functional.silu(cd) @ Wada.t() + wd[OFF_ADA_B:OFF_QKV_W]
    gam_a, alp_a, g_a = mod[:, :C], mod[:, C:2*C], mod[:, 2*C:3*C]
    gam_m, alp_m, g_m = mod[:, 3*C:4*C], mod[:, 4*C:5*C], mod[:, 5*C:6*C]
    h = _ln(x.double()) * (1.0 + alp_a[:, None, :]) + gam_a[:, None, :]
    qkv = h @ wd[OFF_QKV_W:OFF_QKV_B].view(1536, C).t() + \
        wd[OFF_QKV_B:OFF_O_W]
    qkv = qkv.view(B, T, 3, NH, HD)
    q = qkv[:, :, 0].permute(0, 2, 1, 3)
    k = qkv[:, :, 1].permute(0, 2, 1, 3)
    v = qkv[:, :, 2].permute(0, 2, 1, 3)
    attn = (torch.softmax(q @ k.transpose(-1, -2) / (HD ** 0.5), dim=-1)
            @ v).permute(0, 2, 1, 3).reshape(B, T, C)
    proj = attn @ wd[OFF_O_W:OFF_O_B].view(C, C).t() + wd[OFF_O_B:OFF_F1_W]
    x1 = x.double() + g_a[:, None, :] * proj
    h2 = _ln(x1) * (1.0 + alp_m[:, None, :]) + gam_m[:, None, :]
    f1 = _gelu_tanh(h2 @ wd[OFF_F1_W:OFF_F1_B].view(F, C).t() +
                    wd[OFF_F1_B:OFF_F2_W])
    f2 = f1 @ wd[OFF_F2_W:OFF_F2_B].view(C, F).t() + wd[OFF_F2_B:]
    output.copy_((x1 + g_m[:, None, :] * f2).float())
