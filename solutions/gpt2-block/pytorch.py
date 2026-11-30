# GPT-2 block (LeetGPU #74, hard) — PyTorch on the GB10.
# Pre-norm decoder block, fp64 pipeline mirroring the reference:
# LN1 -> QKV matmul+bias -> 12-head non-causal SDPA (heads are
# column slices of the (T, 2304) QKV at [h*64, C+h*64, 2C+h*64),
# scale 0.125) -> attn proj -> +residual -> LN2 -> fc + GELU(tanh)
# -> proj -> +residual. Weight buffer unpacked by the statement
# offsets. Downcast once at the end.
import torch

C, H, DK, F = 768, 12, 64, 3072
W_G1, W_B1 = 0, 768
W_WQKV = 1536
W_WATTN = 1773312
W_G2, W_B2 = 2363904, 2364672
W_WFC = 2365440
W_WPROJ = 4727808


def _gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 *
                                       (x + 0.044715 * x ** 3)))


def _ln(z, g, b):
    mu = z.mean(dim=-1, keepdim=True)
    var = ((z - mu) ** 2).mean(dim=-1, keepdim=True)
    rstd = 1.0 / torch.sqrt(var + 1e-5)
    return (z - mu) * rstd * g + b


def _mm(inmat, w, woff, K, N):
    Wm = w[woff:woff + K * N].view(K, N)
    b = w[woff + K * N:woff + K * N + N]
    return inmat @ Wm + b


def solve(x: torch.Tensor, weights: torch.Tensor,
          output: torch.Tensor, seq_len: int):
    T = seq_len
    wd = weights.double()
    xd = x.double()
    xhat = _ln(xd, wd[W_G1:C], wd[W_B1:W_B1 + C])
    qkv = _mm(xhat, wd, W_WQKV, C, 3 * C)
    attn = torch.zeros(T, C, dtype=torch.float64, device="cuda")
    for h in range(H):
        off = h * DK
        Q = qkv[:, off:off + DK]
        K = qkv[:, C + off:C + off + DK]
        V = qkv[:, 2 * C + off:2 * C + off + DK]
        P = torch.softmax(Q @ K.t() * 0.125, dim=-1)
        attn[:, off:off + DK] = P @ V
    proj = _mm(attn, wd, W_WATTN, C, C)
    x1 = xd + proj
    xhat2 = _ln(x1, wd[W_G2:W_G2 + C], wd[W_B2:W_B2 + C])
    fcn = _mm(xhat2, wd, W_WFC, C, F)
    fcg = _gelu(fcn)
    proj2 = _mm(fcg, wd, W_WPROJ, F, C)
    output.copy_((x1 + proj2).float())
