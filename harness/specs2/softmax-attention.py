# Phase-2 spec: softmax-attention (LeetGPU #6).
# out = softmax(Q @ K^T / sqrt(d), dim=1) @ V, fp32, atol=rtol=1e-4.
# Perf M=512, N=256, d=128.
import torch


def cases():
    cases = []
    fixed = [
        (torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], device="cuda"),
         torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], device="cuda"),
         torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]], device="cuda"),
         2, 3, 4),
    ]
    for q, k, v, m, n, d in fixed:
        o = torch.full((m, d), 777.0, device="cuda")
        cases.append((q, k, v, o, m, n, d))
    for m, n, d in [(4, 4, 8), (64, 32, 16), (512, 256, 128)]:
        q = torch.empty(m, d, device="cuda").uniform_(-0.1, 0.1)
        k = torch.empty(n, d, device="cuda").uniform_(-0.1, 0.1)
        v = torch.empty(n, d, device="cuda").uniform_(-0.1, 0.1)
        o = torch.full((m, d), 777.0, device="cuda")
        cases.append((q, k, v, o, m, n, d))
    return cases


def check(args):
    q, k, v, o, m, n, d = args
    attn = torch.matmul(q, k.t()) / (d ** 0.5)
    attn = torch.softmax(attn, dim=1)
    ref = attn @ v
    return torch.allclose(o, ref, atol=1e-4, rtol=1e-4)
