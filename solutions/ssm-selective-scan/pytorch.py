# SSM selective scan (LeetGPU #94, medium) — PyTorch on the GB10.
# Per (b, d) linear recurrence over N state channels — the #110 GAE
# division-free pattern generalized: h_t = a_t * h_{t-1} + b_t with
# a_t = exp(delta*A[d,:]) (D, N), b_t = delta*B*u (D, N). Sequential
# over T with batched (B*D, N) state updates (T <= 8192 steps of a
# cheap fused multiply-add — the recurrence is inherently serial,
# parallelism is over B*D*N). skip term added vectorized.
import torch


def solve(u: torch.Tensor, delta: torch.Tensor, A: torch.Tensor,
          B: torch.Tensor, C: torch.Tensor, skip: torch.Tensor,
          y: torch.Tensor, batch: int, seq_len: int, d_model: int,
          d_state: int):
    ud = u.double()
    dd = delta.double()
    Ad = A.double()                       # (D, N)
    Bd = B.double()                       # (B, T, N)
    Cd = C.double()
    sk = skip.double()
    yd = torch.zeros(batch, seq_len, d_model, dtype=torch.float64,
                     device="cuda")
    for b in range(batch):
        h = torch.zeros(d_model, d_state, dtype=torch.float64,
                        device="cuda")
        for t in range(seq_len):
            abar = torch.exp(dd[b, t].view(d_model, 1) * Ad)
            bbar = dd[b, t].view(d_model, 1) * Bd[b, t][None, :] * \
                ud[b, t].view(d_model, 1)
            h = abar * h + bbar
            yd[b, t] = (Cd[b, t][None, :] * h).sum(dim=1)
    yd += sk[None, None, :] * ud
    y.copy_(yd.float())
