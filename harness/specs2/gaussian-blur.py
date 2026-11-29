# Phase-2 spec: gaussian-blur (LeetGPU #28).
# conv2d with SAME padding (k//2), single channel, arbitrary kernel:
# out[r,c] = sum_{i,j} in[r+i-ph, c+j-pw]*k[i,j] (zero outside);
# ph=kh//2, pw=kw//2. tol 1e-3 (compare_f). Perf 512x512, 7x7.
import torch


def cases():
    cases = []
    fixed = [
        (torch.arange(16, device="cuda").view(4, 4) / 4.0,
         torch.ones(3, 3, device="cuda") / 9.0, 4, 4, 3, 3),
        (torch.arange(35, device="cuda").view(5, 7) / 7.0,
         torch.tensor([[1.0]], device="cuda"), 5, 7, 1, 1),
        (torch.arange(64, device="cuda").view(8, 8) / 8.0,
         torch.arange(15, device="cuda").view(5, 3) / 15.0, 8, 8, 5, 3),
    ]
    for inp, k, h, w, kh, kw in fixed:
        o = torch.full((h, w), 777.0, device="cuda")
        cases.append((inp, k, o, h, w, kh, kw))
    for h, w, kh, kw in [(64, 64, 7, 7), (512, 512, 7, 7), (33, 40, 4, 6)]:
        inp = torch.empty(h, w, device="cuda").uniform_(-1, 1)
        k = torch.empty(kh, kw, device="cuda").uniform_(-1, 1)
        o = torch.full((h, w), 777.0, device="cuda")
        cases.append((inp, k, o, h, w, kh, kw))
    return cases


def check(args):
    inp, k, o, h, w, kh, kw = args
    ph, pw = kh // 2, kw // 2
    # fp64 reference mirroring the harness loop (zero padding, k//2 shift)
    inp64 = torch.nn.functional.pad(inp.double(), (pw, kw - 1 - pw, ph, kh - 1 - ph))
    ref = torch.nn.functional.conv2d(
        inp64.view(1, 1, *inp64.shape), k.double().view(1, 1, kh, kw)).view(h, w)
    return torch.allclose(o, ref.float(), atol=1e-3, rtol=1e-3)
