# Kimi Delta Attention (LeetGPU #120, medium) — PyTorch.
# Per batch, S_0 = 0; S_t = (I - beta_t k_t k_t^T) Diag(alpha_t) S_{t-1}
# + beta_t k_t v_t^T; o_t = S_t^T q_t. Diag(alpha) scales the ROWS of S
# (left multiply). Sequential over t per batch (the recurrence is
# inherently sequential), vectorized over d. fp64 chain, fp32 I/O.
import torch


def solve(Q, K, V, alpha, beta, output, B, T, d):
    for b in range(B):
        S = torch.zeros(d, d, dtype=torch.float64, device=Q.device)
        for t in range(T):
            a = alpha[b, t].double()
            bt = beta[b, t].double()
            k = K[b, t].double()
            v = V[b, t].double()
            Sd = S * a[:, None]
            S = Sd - (bt * k[:, None]) @ (k[None, :] @ Sd) + \
                (bt * k[:, None]) @ v[None, :]
            output[b, t] = (S.t() @ Q[b, t].double()).float()
