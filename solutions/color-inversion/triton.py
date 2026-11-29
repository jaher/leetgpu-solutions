# Color inversion (LeetGPU #7) — Triton on the GB10 (sm_121).
# IN-PLACE: invert RGB channels (0-2) of a uint8 RGBA image, keep alpha
# (channel 3). One thread per pixel; the 4-channel stride keeps alpha
# untouched by construction.
import torch
import triton
import triton.language as tl


@triton.jit
def _invert_kernel(img_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    p = 4 * offs
    r = tl.load(img_ptr + p, mask=mask)
    g = tl.load(img_ptr + p + 1, mask=mask)
    b = tl.load(img_ptr + p + 2, mask=mask)
    tl.store(img_ptr + p, 255 - r, mask=mask)
    tl.store(img_ptr + p + 1, 255 - g, mask=mask)
    tl.store(img_ptr + p + 2, 255 - b, mask=mask)


def solve(image: torch.Tensor, width: int, height: int):
    n = width * height
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    _invert_kernel[grid](image, n, BLOCK=BLOCK)
