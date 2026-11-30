# GRPO Surrogate Loss (LeetGPU #109) — pure PyTorch (no custom CUDA) on
# the GB10. Group-normalized advantages (POPULATION std over G, +1e-8),
# clipped surrogate min(r*A, rc*A), k3 KL penalty K = exp(d) - d - 1
# with d = log_ref - log_pi; output[0] = -mean(L - beta*K) over B*G*S.
# fp64 accumulation (harness reference is fp64; 4.19M tokens).
import torch


def solve(rewards: torch.Tensor, log_pi: torch.Tensor,
          log_pi_old: torch.Tensor, log_ref: torch.Tensor,
          output: torch.Tensor, clip_eps: float, beta: float,
          B: int, G: int, S: int):
    Rd = rewards.double()
    mu = Rd.mean(dim=1, keepdim=True)
    sigma = torch.sqrt(((Rd - mu) ** 2).mean(dim=1, keepdim=True))
    A = ((Rd - mu) / (sigma + 1e-8))[:, :, None]
    r = torch.exp(log_pi.double() - log_pi_old.double())
    rc = r.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    L = torch.minimum(r * A, rc * A)
    d = log_ref.double() - log_pi.double()
    K = torch.exp(d) - d - 1.0
    output[0] = -(L - beta * K).mean()
