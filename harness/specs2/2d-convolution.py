# Phase-2 spec: 2d-convolution (LeetGPU #10).
# Valid cross-correlation, stride 1: output[r,c] = sum_{i,j}
# input[r+i,c+j]*kernel[i,j]; output (H-Kh+1)x(W-Kw+1). atol=rtol=1e-4
# (compare_f 1e-4). Perf input 3072x3072, kernel 15x15.
import torch


def cases():
    cases = []
    fixed = [
        # identity 1x1 kernel
        (torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cuda"),
         torch.tensor([[2.0]], device="cuda"), 2, 2, 1, 1),
        # kernel size == input size
        (torch.arange(1, 17, device="cuda").view(4, 4) / 4.0,
         torch.arange(1, 17, device="cuda").view(4, 4) / 8.0, 4, 4, 4, 4),
        # non-square input/kernel
        (torch.arange(35, device="cuda").view(5, 7) / 7.0,
         torch.arange(6, device="cuda").view(2, 3) / 3.0, 5, 7, 2, 3),
    ]
    for inp, k, ir, ic, kr, kc in fixed:
        o = torch.full((ir - kr + 1, ic - kc + 1), 777.0, device="cuda")
        cases.append((inp, k, o, ir, ic, kr, kc))
    for ir, ic, kr, kc in [(32, 32, 3, 3), (64, 48, 5, 5),
                           (256, 256, 7, 7), (3072, 3072, 15, 15)]:
        inp = torch.empty(ir, ic, device="cuda").uniform_(-1, 1)
        k = torch.empty(kr, kc, device="cuda").uniform_(-1, 1)
        o = torch.full((ir - kr + 1, ic - kc + 1), 777.0, device="cuda")
        cases.append((inp, k, o, ir, ic, kr, kc))
    return cases


def check(args):
    inp, k, o, ir, ic, kr, kc = args
    # cuDNN's fp32 conv can use TF32 on this arch (measured ~3e-3 error vs
    # fp64 on the 3072x3072 perf case); the harness reference accumulates in
    # fp64, so mirror that with matmul_precision="highest" (no TF32 path).
    with torch.backends.cudnn.flags(allow_tf32=False):
        ref = torch.nn.functional.conv2d(
            inp.view(1, 1, ir, ic), k.view(1, 1, kr, kc)).view(o.shape)
    return torch.allclose(o, ref, atol=1e-4, rtol=1e-4)
