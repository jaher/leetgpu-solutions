# Split-KV Attention Reduction (LeetGPU #128, medium) — PyTorch.
# Flash-decoding split merge: m = max_s lse; w = exp(lse - m);
# output[h,d] = Σ_s w_s·pout[s,h,d] / Σ_s w_s. -inf lse (empty split)
# yields w = 0 and drops out. fp64 chain, fp32 I/O.
import torch


def solve(partial_out, partial_lse, output, num_splits, num_heads,
          head_dim):
    lse = partial_lse.double()
    m = lse.max(dim=0).values
    w = torch.exp(lse - m[None, :])
    o = (w[:, :, None] * partial_out.double()).sum(dim=0)
    output.copy_((o / w.sum(dim=0)[:, None]).float())
