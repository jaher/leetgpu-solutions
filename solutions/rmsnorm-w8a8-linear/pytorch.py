# Fused RMSNorm and W8A8 Linear (LeetGPU #149, hard) — PyTorch.
# RMSNorm (eps 1e-6) → per-token symmetric int8 quant (round-half-even,
# clamp ±127, s=0 → q=0) → exact int64 dot with W rows → dequant
# s_i·w_scale_j·dot. fp64 fp-parts, int64 exact sums, fp32 out.
import torch


def solve(x, gamma, W, w_scale, output, M, N, K):
    xd = x.double()
    gd = gamma.double()
    rms = torch.sqrt((xd * xd).mean(dim=1) + 1e-6)
    y = xd / rms[:, None] * gd[None, :]
    amax = y.abs().max(dim=1).values
    s = amax / 127.0
    safe_s = s.clamp(min=1e-30)
    q = torch.where((s > 0)[:, None],
                    torch.round(y / safe_s[:, None]),
                    torch.zeros_like(y)).clamp(-127, 127).to(torch.int64)
    Wi = W.to(torch.int64)
    dots = torch.zeros(M, N, dtype=torch.int64, device=x.device)
    for j in range(N):
        dots[:, j] = (q * Wi[j][None, :]).sum(dim=1)   # exact int64 sums
    output.copy_((s.double()[:, None] * w_scale.double()[None, :] *
                  dots.double()).float())
