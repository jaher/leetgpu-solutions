# Vision Transformer Patch Embedding (LeetGPU #118, medium) — PyTorch.
# token[b][n][d] = bias[d] + Σ_{c,i,j} images[b,c,py*P+i,px*P+j] ·
#                  patch_weight[d,c,i,j]
# output row 0 = cls_token + pos_embed[0]; row n+1 = token[b][n] +
# pos_embed[n+1]. Implemented as a Conv2d-free unfold matmul: patches
# (B, C*P*P, N) via unfold, weight (D, C*P*P), batched GEMM, then the
# CLS row and pos addition. fp64 chain, fp32 I/O.
import torch


def solve(images, patch_weight, patch_bias, cls_token, pos_embed, output,
          B, C, H, W, P, D):
    gh, gw = H // P, W // P
    N = gh * gw
    img = images.double()
    # (B, C*P*P, N): patches flattened in (c, i, j) order matching
    # patch_weight (D, C, P, P)
    unf = torch.nn.functional.unfold(img.view(B, C, H, W), (P, P),
                                     stride=(P, P))     # (B, C*P*P, N)
    w = patch_weight.double().view(D, C * P * P)       # (D, C*P*P)
    tok = torch.einsum("bpn,dp->bnd", unf.double(), w) + patch_bias.double()
    seq = torch.zeros(B, N + 1, D, dtype=torch.float64, device=images.device)
    seq[:, 1:] = tok
    seq[:, 0] = cls_token.double()
    output.copy_((seq + pos_embed.double()[None, :, :]).float())
