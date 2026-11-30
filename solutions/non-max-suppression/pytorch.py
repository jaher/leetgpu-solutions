# Non-Maximum Suppression (LeetGPU #117, hard) — PyTorch.
# Greedy NMS in score order (ties by increasing index — stable argsort
# of -scores): keep unsuppressed boxes, suppress later-in-order boxes
# with IoU strictly > threshold. Vectorized suppression sweep per kept
# box (mask over the remaining order); keep indexed by original order.
import torch


def solve(boxes, scores, keep, iou_threshold, N):
    bx = boxes.double()
    areas = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
    order = torch.argsort(-scores.double(), stable=True)
    suppressed = torch.zeros(N, dtype=torch.bool, device=boxes.device)
    keep.zero_()                                    # every entry written
    for oi in range(N):
        i = order[oi].item()
        if suppressed[i]:
            continue
        keep[i] = 1
        later = order[oi + 1:]
        later = later[~suppressed[later]]
        if later.numel() == 0:
            continue
        w = (torch.minimum(bx[i, 2], bx[later, 2]) -
             torch.maximum(bx[i, 0], bx[later, 0])).clamp(min=0.0)
        h = (torch.minimum(bx[i, 3], bx[later, 3]) -
             torch.maximum(bx[i, 1], bx[later, 1])).clamp(min=0.0)
        inter = w * h
        union = areas[i] + areas[later] - inter
        iou = inter / union
        suppressed[later[iou > iou_threshold]] = True
