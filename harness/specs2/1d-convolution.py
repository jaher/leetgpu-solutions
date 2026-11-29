# Phase-2 spec: 1d-convolution (LeetGPU #9).
# Cross-correlation, VALID padding: output[i] = sum_j input[i+j]*kernel[j];
# output size input_size - kernel_size + 1. atol=rtol=1e-4. Perf
# input 1.5M, kernel 2047 (3e9 MACs).
import torch


def cases():
    cases = []
    fixed = [
        (torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device="cuda"),
         torch.tensor([1.0, 0.0, -1.0], device="cuda"), 5, 3),
        (torch.tensor([7.0], device="cuda"),
         torch.tensor([2.0], device="cuda"), 1, 1),
        (torch.randn(64, device="cuda"), torch.randn(7, device="cuda"), 64, 7),
        (torch.randn(517, device="cuda"), torch.randn(16, device="cuda"), 517, 16),
    ]
    for inp, k, isz, ksz in fixed:
        o = torch.full((isz - ksz + 1,), 777.0, device="cuda")
        cases.append((inp, k, o, isz, ksz))
    isz, ksz = 1_500_000, 2047
    inp = torch.empty(isz, device="cuda").uniform_(-1, 1)
    k = torch.empty(ksz, device="cuda").uniform_(-1, 1)
    o = torch.full((isz - ksz + 1,), 777.0, device="cuda")
    cases.append((inp, k, o, isz, ksz))
    return cases


def check(args):
    inp, k, o, isz, ksz = args
    ref = torch.nn.functional.conv1d(inp.view(1, 1, -1), k.view(1, 1, -1)).view(-1)
    return torch.allclose(o, ref, atol=1e-4, rtol=1e-4)
