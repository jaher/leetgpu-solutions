# Non-Maximum Suppression (LeetGPU #117, hard) — Triton.
# Greedy NMS, split into a parallel ranking kernel + a single-program
# sequential walk (the survivor chain is inherently sequential):
#   1. _order_kernel: one program per box i — rank[i] = #{j :
#      score_j > score_i OR (score_j == score_i AND j < i)} (stable
#      score-desc order, ties by increasing index).
#   2. _walk_kernel: ONE program loops rank r = 0..N-1; at each step
#      it (a) locates the owner box j with rank[j] == r via a masked
#      min-scan, (b) if unsuppressed: keep[j] = 1 and computes the IoU
#      of j against ALL boxes at once (fp64, clamped w/h), suppressing
#      later-ranked unsuppressed boxes with IoU strictly > thr.
#      keep stays 0 elsewhere (zero-initialized by the wrapper).
# fp64 IoU math, int32 keeps.
import torch
import triton
import triton.language as tl


@triton.jit
def _order_kernel(scores_ptr, rank_ptr, N, BLOCK_N: tl.constexpr):
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    m = offs < N
    si = tl.load(scores_ptr + i)
    sj = tl.load(scores_ptr + offs, mask=m, other=-1.0)
    before = tl.where(m & ((sj > si) | ((sj == si) & (offs < i))), 1, 0)
    tl.store(rank_ptr + i, tl.sum(before, axis=0))


@triton.jit
def _walk_kernel(boxes_ptr, rank_ptr, keep_ptr, sup_ptr, N, thr,
                 BLOCK_N: tl.constexpr):
    offs = tl.arange(0, BLOCK_N)
    m = offs < N
    rank = tl.load(rank_ptr + offs, mask=m, other=2147483647)
    x1 = tl.load(boxes_ptr + offs * 4 + 0, mask=m, other=0.0).to(tl.float64)
    y1 = tl.load(boxes_ptr + offs * 4 + 1, mask=m, other=0.0).to(tl.float64)
    x2 = tl.load(boxes_ptr + offs * 4 + 2, mask=m, other=0.0).to(tl.float64)
    y2 = tl.load(boxes_ptr + offs * 4 + 3, mask=m, other=0.0).to(tl.float64)
    area = (x2 - x1) * (y2 - y1)
    for r in range(0, BLOCK_N):
        if r < N:
            is_owner = m & (rank == r)
            j = tl.min(tl.where(is_owner, offs, 2147483647), axis=0)
            supj = tl.load(sup_ptr + j, mask=j < N, other=1)
            if supj == 0:
                tl.store(keep_ptr + j, 1)
                jx1 = tl.load(boxes_ptr + j * 4 + 0).to(tl.float64)
                jy1 = tl.load(boxes_ptr + j * 4 + 1).to(tl.float64)
                jx2 = tl.load(boxes_ptr + j * 4 + 2).to(tl.float64)
                jy2 = tl.load(boxes_ptr + j * 4 + 3).to(tl.float64)
                jarea = (jx2 - jx1) * (jy2 - jy1)
                w = tl.minimum(x2, jx2) - tl.maximum(x1, jx1)
                h = tl.minimum(y2, jy2) - tl.maximum(y1, jy1)
                w = tl.maximum(w, 0.0)
                h = tl.maximum(h, 0.0)
                inter = w * h
                union = area + jarea - inter
                iou = inter / union
                later = m & (rank > r)
                supv = tl.load(sup_ptr + offs, mask=m, other=1)
                hit = later & (supv == 0) & (iou > thr)
                tl.store(sup_ptr + offs, 1, mask=hit)


def solve(boxes, scores, keep, iou_threshold, N):
    dev = boxes.device
    BLOCK_N = 32768
    rank = torch.empty(N, dtype=torch.int32, device=dev)
    sup = torch.zeros(N, dtype=torch.int32, device=dev)
    keep.zero_()                                   # every entry written
    _order_kernel[(N,)](scores, rank, N, BLOCK_N)
    _walk_kernel[(1,)](boxes, rank, keep, sup, N, float(iou_threshold),
                       BLOCK_N)
