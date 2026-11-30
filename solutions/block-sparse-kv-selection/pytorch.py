# Block-Sparse KV Selection Attention (LeetGPU #119, hard) — PyTorch.
# Decode-step block-sparse attention: mean-pooled block keys scored by
# the unscaled query dot; top-min(ns, nb) blocks (stable argsort of
# -scores: ties -> smaller index); softmax over the union of selected
# positions with scale 1/sqrt(D). fp64 chain, fp32 I/O.
import torch


def solve(Q, K, V, output, num_heads, seq_len, head_dim, block_size,
          num_selected):
    H, S, D = num_heads, seq_len, head_dim
    nb = (S + block_size - 1) // block_size
    Qd = Q.double()
    Kd = K.double()
    Vd = V.double()
    # per-head block scores: mean-pool K over blocks (tail partial
    # averages existing positions via a padded mean)
    idx = torch.arange(S, device=K.device)
    blk = idx // block_size                       # (S,)
    cnt = torch.zeros(nb, dtype=torch.float64, device=K.device)
    cnt.scatter_add_(0, blk, torch.ones(S, dtype=torch.float64,
                                        device=K.device))
    kbar = torch.zeros(H, nb, D, dtype=torch.float64, device=K.device)
    kbar.index_add_(1, blk, Kd)
    kbar /= cnt[None, :, None]
    scores = torch.einsum("hd,hbd->hb", Qd, kbar)  # unscaled
    keep_n = min(num_selected, nb)
    order = torch.argsort(-scores, dim=1, stable=True)[:, :keep_n]
    for h in range(H):
        pos = []
        for b in order[h].tolist():
            lo = b * block_size
            hi = min((b + 1) * block_size, S)
            pos.extend(range(lo, hi))
        pos = torch.tensor(pos, device=K.device)
        sc = (Kd[h, pos] @ Qd[h]) / (D ** 0.5)
        w = torch.softmax(sc, dim=0)
        output[h] = (w @ Vd[h, pos]).float()
