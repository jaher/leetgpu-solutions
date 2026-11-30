# Phase-2 spec: jacobi-stencil-2d (LeetGPU #69).
# One 5-point stencil iteration on the interior; boundary copied:
# out[r,c] = 0.25*(in[r-1,c]+in[r+1,c]+in[r,c-1]+in[r,c+1]) for
# interior, out = in on the border. Reference fp64 (mirrors the
# harness; the 0.25*... average is exact-class in fp32). atol=rtol=1e-5.
# Perf 8192x8192.
import torch


def cases():
    cases = []
    for rows, cols in [(1, 1), (2, 2), (3, 3), (5, 7), (16, 16), (64, 48),
                       (257, 129)]:
        x = torch.empty(rows, cols, device="cuda").uniform_(-1, 1)
        o = torch.full((rows, cols), 777.0, device="cuda")
        cases.append((x, o, rows, cols))
    return cases


def check(args):
    x, o, rows, cols = args
    ref = x.clone()
    if rows > 2 and cols > 2:
        ref[1:-1, 1:-1] = 0.25 * (x[:-2, 1:-1] + x[2:, 1:-1]
                                  + x[1:-1, :-2] + x[1:-1, 2:])
    return torch.allclose(o, ref, atol=1e-5, rtol=1e-5)
