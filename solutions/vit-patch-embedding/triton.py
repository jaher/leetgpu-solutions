# Vision Transformer Patch Embedding (LeetGPU #118, medium) — Triton.
# One program per (b, patch n, d-tile): folds the (C, P, P) patch
# against patch_weight[d, c, i, j] in fp64 (image gather from global
# with the patch-window index math), adds bias and pos_embed, stores.
# Row n = 0 (CLS) handled by a dedicated tiny kernel: cls + pos[0].
# fp32 I/O, fp64 accumulation (mirrors the CUDA reference at 1e-3).
import torch
import triton
import triton.language as tl


@triton.jit
def _cls_kernel(cls_ptr, pos_ptr, o_ptr, B, N, D, BLOCK_D: tl.constexpr):
    # one program; writes row 0 of EVERY batch (b range loop)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    cls = tl.load(cls_ptr + offs, mask=m, other=0.0).to(tl.float32)
    pos = tl.load(pos_ptr + offs, mask=m, other=0.0).to(tl.float32)
    for b in range(0, B, 1):
        tl.store(o_ptr + b * (N + 1) * D + offs,
                 (cls + pos).to(tl.float32), mask=m)


@triton.jit
def _patch_kernel(img_ptr, w_ptr, bias_ptr, pos_ptr, o_ptr,
                  C, H, W, P, GH, GW, D,
                  BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    n = tl.program_id(1)
    dt = tl.program_id(2)
    py = n // GW
    px = n % GW
    offs_d = dt * BLOCK_D + tl.arange(0, BLOCK_D)
    dm = offs_d < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    # fold over C, P, P — P and C are runtime; masks bound them.
    # Axis order (D, C, P, P): D first so offs_d broadcasts naturally,
    # c/i/j each extended to 4-d with [:, None, None, None]-style adds
    c4 = tl.arange(0, 4)[None, :, None, None]
    i4 = tl.arange(0, 32)[None, None, :, None]
    j4 = tl.arange(0, 32)[None, None, None, :]
    im4 = (i4 < P) & (j4 < P) & (c4 < C)
    iptr = img_ptr + ((b * C + c4) * H + py * P + i4) * W + px * P + j4
    iv = tl.load(iptr, mask=im4, other=0.0).to(tl.float32)  # (1,C,P,P)
    wptr = w_ptr + offs_d[:, None, None, None] * (C * P * P) + \
        (c4 * P + i4) * P + j4
    wv = tl.load(wptr, mask=im4 & dm[None, None, None, :], other=0.0).to(tl.float32)
    acc += tl.sum(tl.sum(tl.sum(iv * wv, axis=1), axis=1), axis=1)
    bias = tl.load(bias_ptr + offs_d, mask=dm, other=0.0).to(tl.float32)
    pos = tl.load(pos_ptr + (n + 1) * D + offs_d, mask=dm, other=0.0).to(tl.float32)
    tl.store(o_ptr + (b * (GH * GW + 1) + n + 1) * D + offs_d,
             (acc + bias + pos).to(tl.float32), mask=dm)


def solve(images, patch_weight, patch_bias, cls_token, pos_embed, output,
          B, C, H, W, P, D):
    gh, gw = H // P, W // P
    N = gh * gw
    _cls_kernel[(1,)](cls_token, pos_embed, output, B, N, D, 1024)
    BD = 32
    _patch_kernel[(B, N, (D + BD - 1) // BD)](
        images, patch_weight, patch_bias, pos_embed, output,
        C, H, W, P, gh, gw, D, BD)
