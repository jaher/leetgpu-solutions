# Phase-2 spec: rgb-to-grayscale (LeetGPU #66).
# gray[p] = 0.299*R + 0.587*G + 0.114*B; input flat (h*w*3) RGB, output
# (h*w). Output pre-filled with 777, atol=rtol=1e-5. Perf 2048x2048.
import torch


def cases():
    cases = []
    # statement example: red/green/blue/gray pixels
    x = torch.tensor([255.0, 0.0, 0.0, 0.0, 255.0, 0.0, 0.0, 0.0, 255.0,
                      128.0, 128.0, 128.0], device="cuda")
    o = torch.full((4,), 777.0, device="cuda")
    cases.append((x, o, 2, 2))
    for w, h in [(3, 1), (1, 3), (517, 307), (2048, 2048)]:
        n = w * h
        x = torch.randint(0, 256, (3 * n,), device="cuda").float()
        o = torch.full((n,), 777.0, device="cuda")
        cases.append((x, o, w, h))
    return cases


def check(args):
    x, o, w, h = args
    rgb = x.view(h, w, 3)
    ref = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).flatten()
    return torch.allclose(o, ref, atol=1e-5, rtol=1e-5)
