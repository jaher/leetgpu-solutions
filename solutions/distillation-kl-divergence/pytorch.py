# Distillation KL Divergence (LeetGPU #150, medium) — PyTorch.
# Forward KL(teacher || student) per row with temperature softening,
# numerically stable via the log-sum-exp form:
#   log p = a - LSE(a); log q = b - LSE(b)
#   kl_i = Σ_j p_ij (log p_ij - log q_ij)
# (equivalently Σ p(a−b) + LSE(b) − LSE(a)). fp64 chain, fp32 I/O.
import torch


def solve(teacher_logits, student_logits, kl, temperature, N, V):
    a = teacher_logits.double() / temperature
    b = student_logits.double() / temperature
    lse_a = torch.logsumexp(a, dim=1)
    lse_b = torch.logsumexp(b, dim=1)
    log_p = a - lse_a[:, None]
    log_q = b - lse_b[:, None]
    p = torch.exp(log_p)
    kl.copy_((p * (log_p - log_q)).sum(dim=1).float())
