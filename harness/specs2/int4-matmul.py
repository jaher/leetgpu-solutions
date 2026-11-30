# Phase-2 spec: int4-matmul (LeetGPU #81, medium).
# W4A16: y = x @ dequant(w_q, scales).T. w_q (N, K/2) uint8: HIGH nibble
# = w[n, 2i] (even k), LOW = odd k; value = nibble - 8 in [-8, 7].
# Group-wise scales (N, K/G) fp16: W[n,k] = (nib-8)*scales[n, k//G].
# x/y fp16. Reference fp64 (like the CUDA harness), tol atol=0.05
# rtol=0.01. Perf 4096^3 G=128 (reduced).
import torch


def cases():
    cases = []
    specs = [(1, 1, 4, 2), (2, 3, 8, 4), (16, 16, 32, 8),
             (32, 64, 128, 32), (64, 64, 128, 128),
             (256, 256, 256, 64), (512, 512, 512, 128)]
    g = torch.Generator(device="cuda").manual_seed(7)
    for M, N, K, G in specs:
        x = (torch.empty(M, K, device="cuda", dtype=torch.float16)
             .uniform_(-2, 2, generator=g))
        # nibbles uniform [0,15], high = even k
        nib = torch.randint(0, 16, (N, K), device="cuda", generator=g,
                            dtype=torch.int32)
        wq = (nib[:, 0::2] << 4) | nib[:, 1::2]
        wq = wq.to(torch.uint8).contiguous()
        s = (torch.empty(N, K // G, device="cuda", dtype=torch.float16)
             .uniform_(0.01, 0.1, generator=g))
        y = torch.full((M, N), float("nan"), device="cuda", dtype=torch.float16)
        cases.append((x, wq, s, y, M, N, K, G))
    return cases


def check(args):
    x, wq, s, y, M, N, K, G = args
    nib_hi = (wq.int() >> 4) & 0xF          # even k
    nib_lo = wq.int() & 0xF                 # odd k
    nib = torch.stack([nib_hi, nib_lo], dim=-1).reshape(N, K)
    w = (nib - 8).double() * s.double().repeat_interleave(G, dim=1)
    ref = (x.double() @ w.t())
    return torch.allclose(y.float(), ref.float(), atol=0.05, rtol=0.01)
