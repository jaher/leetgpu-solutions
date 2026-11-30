# Phase-2 spec: min-p-sampling (LeetGPU #104, medium).
# probs = masked_e / sum(masked_e) where e = exp(z - rowmax) and
# masked e < min_p -> 0 (compare in the E DOMAIN, not p domain —
# mathematically equivalent since p = e/sum, but the float compare
# follows the reference exactly). tol atol=rtol=1e-5 (fp64 ref).
# Cases mirror the CUDA spec: handmade rows (tied maxima, min_p=0,
# 0.99, all-zero logits), random, peaked spikes, perf 64x128000.
import torch


def _reference(logits, min_p, B, V):
    out = torch.zeros(B, V, dtype=torch.float64, device="cuda")
    ld = logits.double()
    for b in range(B):
        m = ld[b].max()
        e = torch.exp(ld[b] - m)
        e = torch.where(e < min_p, torch.zeros_like(e), e)
        out[b] = e / e.sum()
    return out


def cases():
    cases = []
    handmade = [
        (1, 3, 0.05, [1.0, 2.0, 3.0]),
        (1, 4, 0.5, [3.0, 3.0, 1.0, -2.0]),            # tied maxima
        (2, 5, 0.0, [-1, 0, 1, 2, 3, 0.5, 0.5, 0.5, 0.5, 0.5]),  # min_p=0
        (3, 6, 0.99, [0, 1, 5, 2, 3, -1, 10, -10, 0, 0, 0, 0,
                      1, 2, 3, 4, 5, 6]),              # near-1
        (2, 8, 0.1, [0.0] * 16),                        # all-zero logits
    ]
    for B, V, mp, vals in handmade:
        logits = torch.tensor(vals, device="cuda").reshape(B, V).float()
        probs = torch.full((B, V), 777.0, device="cuda")
        cases.append((logits, probs, mp, B, V))
    g = torch.Generator(device="cuda").manual_seed(104)
    specs = [(4, 128, 0.1), (8, 255, 0.05), (16, 32000, 0.1),
             (64, 4096, 0.02)]
    for B, V, mp in specs:
        logits = torch.empty(B, V, device="cuda").uniform_(-50, 50,
                                                           generator=g)
        probs = torch.full((B, V), 777.0, device="cuda")
        cases.append((logits, probs, mp, B, V))
    # peaked: mostly -5 with spikes
    B, V = 4, 1024
    logits = torch.full((B, V), -5.0, device="cuda")
    logits[0, 17] = 10.0
    logits[0, 99] = 9.5
    logits[1, 3] = 8.0
    logits[2, 500] = 7.0
    logits[3, 1000] = 12.0
    logits[3, 0] = 11.0
    probs = torch.full((B, V), 777.0, device="cuda")
    cases.append((logits, probs, 0.05, B, V))
    return cases


def check(args):
    logits, probs, min_p, B, V = args
    ref = _reference(logits, min_p, B, V)
    return torch.allclose(probs, ref.float(), atol=1e-5, rtol=1e-5)
