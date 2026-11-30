# Phase-2 spec: causal-depthwise-conv1d (LeetGPU #90, medium).
# out[b,l,d] = bias[d] + sum_k w[d,k] * x[b, l+k-(K-1), d], src<0 -> 0.
# NOTE: the CUDA harness reference indexes src = l + k - (K-1) — the
# kernel REVERSED relative to the doc's w[d,k]*x[l-k] formula (equals
# F.conv1d with left-pad K-1 and the UNflipped weight; the doc's
# asymmetric-kernel example contradicts the harness, and the harness
# is what grades). A first draft of this reference had a tensor-view
# aliasing bug (acc = bd[d] is a VIEW; += mutated the bias, leaking
# l=0 mass into every later l) — fixed with a +0.0 copy.
# Channels-last (B, L, D). fp32, fp64 ref, tol 1e-4. Cases mirror the
# CUDA spec. Perf B=8 L=2048 D=4096 K=4.
import torch


def _reference(x, w, b, B, L, D, K):
    out = torch.zeros(B, L, D, dtype=torch.float64, device="cuda")
    xd = x.double()
    wd = w.double()
    bd = b.double()
    for bi in range(B):
        for l in range(L):
            for d in range(D):
                acc = bd[d] + 0.0  # new tensor — a plain view would mutate the bias
                for k in range(K):
                    src = l + k - (K - 1)
                    if src >= 0:
                        acc += wd[d, k] * xd[bi, src, d]
                out[bi, l, d] = acc
    return out


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(90)
    specs = [  # (B, L, D, K)
        (1, 1, 1, 1), (1, 2, 1, 2), (2, 3, 4, 3), (1, 8, 4, 3),
        (1, 16, 8, 4), (2, 32, 16, 4), (4, 64, 32, 4), (3, 30, 12, 3),
        (2, 100, 24, 4), (2, 256, 128, 4),
    ]
    for i, (B, L, D, K) in enumerate(specs):
        x = torch.empty(B, L, D, device="cuda").uniform_(-1, 1, generator=g)
        w = torch.empty(D, K, device="cuda").uniform_(-1, 1, generator=g)
        b = torch.empty(D, device="cuda").uniform_(-0.5, 0.5, generator=g)
        out = torch.full((B, L, D), 777.0, device="cuda")
        cases.append((x, w, b, out, B, L, D, K))
    # zeros input
    x = torch.zeros(1, 8, 4, device="cuda")
    w = torch.empty(4, 3, device="cuda").uniform_(-1, 1, generator=g)
    b = torch.empty(4, device="cuda").uniform_(-0.5, 0.5, generator=g)
    out = torch.full((1, 8, 4), 777.0, device="cuda")
    cases.append((x, w, b, out, 1, 8, 4, 3))
    # (the doc's handmade example contradicts the harness reference —
    # excluded; see header note)
    return cases


def check(args):
    x, w, b, out, B, L, D, K = args
    ref = _reference(x, w, b, B, L, D, K)
    return torch.allclose(out, ref.float(), atol=1e-4, rtol=1e-4)
