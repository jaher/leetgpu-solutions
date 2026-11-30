# Phase-2 spec: hadamard-transform (LeetGPU #103, medium).
# Orthonormal Walsh-Hadamard transform per row: in-place butterfly
# stages h=1,2,4,...,N/2 ((a,b) -> (a+b, a-b)), then / sqrt(N).
# N power of two. fp32, fp64 ref (mirrors CUDA harness), tol
# atol=rtol=1e-4. Cases: CUDA spec's handmade + random sizes.
import torch


def _reference(x, B, N):
    out = x.double().clone()
    for b in range(B):
        row = out[b]
        h = 1
        while h < N:
            blk = 0
            while blk < N:
                for j in range(h):
                    a = row[blk + j].item()
                    b2 = row[blk + j + h].item()
                    row[blk + j] = a + b2
                    row[blk + j + h] = a - b2
                blk += 2 * h
            h <<= 1
        row /= N ** 0.5
    return out


def cases():
    cases = []
    handmade = [
        (3, 1, [1.5, -2.0, 0.0]),
        (1, 2, [1.0, -1.0]),
        (2, 4, [1.0, 2.0, 3.0, 4.0, -1.0, 0.5, -0.5, 1.0]),
        (1, 4, [1.0, 2.0, 3.0, 4.0]),   # statement example
    ]
    for B, N, v in handmade:
        x = torch.tensor(v, device="cuda").reshape(B, N)
        out = torch.full((B, N), 777.0, device="cuda")
        cases.append((x, out, B, N))
    g = torch.Generator(device="cuda").manual_seed(103)
    for B, N in [(4, 16), (2, 8), (8, 32), (32, 128), (4, 1024),
                 (1000, 64), (256, 2048), (64, 4096)]:
        x = torch.empty(B, N, device="cuda").uniform_(-1, 1, generator=g)
        out = torch.full((B, N), 777.0, device="cuda")
        cases.append((x, out, B, N))
    return cases


def check(args):
    x, out, B, N = args
    ref = _reference(x, B, N)
    return torch.allclose(out, ref.float(), atol=1e-4, rtol=1e-4)
