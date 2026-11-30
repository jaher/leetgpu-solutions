# Hadamard Transform (LeetGPU #103) — pure PyTorch (no custom CUDA) on
# the GB10. Fast Walsh-Hadamard per row: log2(N) vectorized butterfly
# stages — for stage h, split indices into left (bit h == 0) and right
# partners via index arithmetic on a precomputed arange; (a, b) ->
# (a+b, a-b) via scatter-free gather, then / sqrt(N). fp32.
import torch


def solve(x: torch.Tensor, output: torch.Tensor, B: int, N: int):
    y = x.clone()
    idx = torch.arange(N, device="cuda")
    h = 1
    while h < N:
        # partner index: j XOR h
        j2 = idx ^ h
        a = y[:, idx]          # y[j]
        b = y[:, j2]           # y[j^h]
        # for j with bit h set, (a, b) = (y[j], y[j^h]) — the butterfly
        # writes y[j] = a+b when bit is 0 (j is the left element) and
        # y[j] = a-b when bit is 1 (j is the right element, its partner
        # a = y[j^h] is the LEFT element):
        #   left (bit0):  new = y[j] + y[j^h] = a + b
        #   right (bit1): new = y[j^h] - y[j]... careful: right element
        #   of pair (j^h, j) is y[j] = y[left] - y[right] where left =
        #   j^h. So new y[j] = y[j^h] - y[j] = b_old[j^h] - b_old[j].
        # Using gather-only ops: new[j] = a + b if bit==0 else b - a,
        # where a = old[j], b = old[j^h] — consistent for both sides.
        bit = (idx & h) != 0
        new = torch.where(bit, b - a, a + b)
        y = new
        h <<= 1
    output.copy_(y / (N ** 0.5))
