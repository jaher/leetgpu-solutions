# Phase-2 spec: 3d-convolution (LeetGPU #11).
# Valid 3-D cross-correlation, stride 1, depth-major layout:
# out[z,y,x] = sum_{dz,dy,dx} in[z+dz,y+dy,x+dx]*k[dz,dy,dx];
# output (D-Kd+1)x(R-Kr+1)x(C-Kc+1). tol 1e-5 (compare 1e-4 used).
# Perf input 256x128x128, kernel 5x5x5.
import torch


def cases():
    cases = []
    fixed = [
        (torch.arange(64, device="cuda").view(4, 4, 4) / 16.0,
         torch.ones(1, 1, 1, device="cuda"), 4, 4, 4, 1, 1, 1),
        (torch.arange(64, device="cuda").view(4, 4, 4) / 32.0,
         torch.arange(64, device="cuda").view(4, 4, 4) / 64.0, 4, 4, 4, 4, 4, 4),
        (torch.arange(210, device="cuda").view(6, 5, 7) / 21.0,
         torch.arange(12, device="cuda").view(2, 3, 2) / 6.0, 6, 5, 7, 2, 3, 2),
    ]
    for inp, k, d, r, c, kd, kr, kc in fixed:
        o = torch.full((d - kd + 1, r - kr + 1, c - kc + 1), 777.0, device="cuda")
        cases.append((inp, k, o, d, r, c, kd, kr, kc))
    for d, r, c, kd, kr, kc in [(32, 32, 32, 3, 3, 3), (64, 48, 40, 5, 5, 5),
                                (256, 128, 128, 5, 5, 5)]:
        inp = torch.empty(d, r, c, device="cuda").uniform_(-1, 1)
        k = torch.empty(kd, kr, kc, device="cuda").uniform_(-1, 1)
        o = torch.full((d - kd + 1, r - kr + 1, c - kc + 1), 777.0, device="cuda")
        cases.append((inp, k, o, d, r, c, kd, kr, kc))
    return cases


def check(args):
    inp, k, o, d, r, c, kd, kr, kc = args
    # fp64 reference (TF32-free by construction); conv3d over-loads the
    # dims into (N, C, D, H, W): N=1, C=1, D=d, H=r, W=c
    ref = torch.nn.functional.conv3d(
        inp.double().view(1, 1, d, r, c), k.double().view(1, 1, kd, kr, kc))
    return torch.allclose(o, ref.view(o.shape).float(), atol=1e-4, rtol=1e-4)
