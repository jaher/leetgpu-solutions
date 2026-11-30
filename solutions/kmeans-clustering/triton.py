# K-means clustering (LeetGPU #20, hard) — Triton on the GB10
# (sm_121). Per iteration, two kernels (the CUDA design):
#   assign: one program per point, scans all k centroids (scalar
#     loop, fp32 squared distances, strict < keeps the FIRST minimum
#     on ties = lowest index), writes the label; the host detects
#     convergence by comparing label tensors (no atomics needed).
#   update: one program per centroid, streams all n points summing
#     x/y of assigned points in fp64, then divides (or keeps the old
#     centroid if empty). Thread-per-centroid-block like the CUDA
#     block-per-centroid: the O(n*k) update pass is fine at the perf
#     shape (10k*5) and matches the reference arithmetic.
# Centroids ping-pong in device tensors; final copy-out once.
import torch
import triton
import triton.language as tl


@triton.jit
def _assign_kernel(dx_ptr, dy_ptr, cx_ptr, cy_ptr, lab_ptr, n, k):
    i = tl.program_id(0)
    x = tl.load(dx_ptr + i)
    y = tl.load(dy_ptr + i)
    best = 0
    bd = (x - tl.load(cx_ptr + 0)) * (x - tl.load(cx_ptr + 0)) + \
         (y - tl.load(cy_ptr + 0)) * (y - tl.load(cy_ptr + 0))
    for c in range(1, k):
        ddx = x - tl.load(cx_ptr + c)
        ddy = y - tl.load(cy_ptr + c)
        d = ddx * ddx + ddy * ddy
        if d < bd:
            bd = d
            best = c
    tl.store(lab_ptr + i, best)


@triton.jit
def _update_kernel(dx_ptr, dy_ptr, lab_ptr, cx_ptr, cy_ptr, n, k,
                   BN: tl.constexpr):
    c = tl.program_id(0)
    sx = tl.zeros((), dtype=tl.float64)
    sy = tl.zeros((), dtype=tl.float64)
    cnt = tl.zeros((), dtype=tl.float64)
    for b0 in range(0, n, BN):
        offs = b0 + tl.arange(0, BN)
        m = offs < n
        lv = tl.load(lab_ptr + offs, mask=m, other=-1)
        xv = tl.load(dx_ptr + offs, mask=m, other=0.0)
        yv = tl.load(dy_ptr + offs, mask=m, other=0.0)
        hit = (lv == c).to(tl.float64)
        sx += tl.sum(hit * xv.to(tl.float64), axis=0)
        sy += tl.sum(hit * yv.to(tl.float64), axis=0)
        cnt += tl.sum(hit, axis=0)
    if cnt > 0.0:
        tl.store(cx_ptr + c, (sx / cnt).to(tl.float32))
        tl.store(cy_ptr + c, (sy / cnt).to(tl.float32))
    # cnt == 0: empty cluster keeps its previous centroid


def solve(data_x: torch.Tensor, data_y: torch.Tensor,
          initial_centroid_x: torch.Tensor, initial_centroid_y: torch.Tensor,
          labels: torch.Tensor, final_centroid_x: torch.Tensor,
          final_centroid_y: torch.Tensor, sample_size: int, k: int,
          max_iterations: int):
    n = sample_size
    cx = initial_centroid_x.clone()
    cy = initial_centroid_y.clone()
    lab = torch.zeros(n, dtype=torch.int32, device="cuda")
    BN = 1024
    for it in range(max_iterations):
        prev = lab.clone()
        _assign_kernel[(n,)](data_x, data_y, cx, cy, lab, n, k,
                             num_warps=1)
        _update_kernel[(k,)](data_x, data_y, lab, cx, cy, n, k, BN=BN,
                             num_warps=8)
        if torch.equal(lab, prev):
            break
    labels.copy_(lab)
    final_centroid_x.copy_(cx)
    final_centroid_y.copy_(cy)
