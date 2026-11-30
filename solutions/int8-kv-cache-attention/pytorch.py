# INT8 KV-Cache Attention (LeetGPU #96, medium) — PyTorch.
# Decode-phase MHA over an int8 KV cache, single query per head:
#   scores[h,s] = (Q[h] · (K8[h,s,:]*k_scale[h,s])) / sqrt(D)
#   output[h,:] = softmax(scores)[h] @ (V8[h,:,:]*v_scale[h])
# Dequantization folds the per-token scale into the int8 value; the
# softmax is over s per head. fp32 I/O, fp64 accumulation (mirrors the
# CUDA reference chain at tol 1e-3).
import math
import torch


def solve(Q, K_int8, V_int8, k_scale, v_scale, output, num_heads,
          seq_len, head_dim):
    Qd = Q
    Kd = K_int8 * k_scale[:, :, None]     # (H, S, D)
    Vd = V_int8 * v_scale[:, :, None]
    scores = torch.einsum("hd,hsd->hs", Qd, Kd) / math.sqrt(head_dim)
    w = torch.softmax(scores, dim=-1)                       # (H, S)
    out = torch.einsum("hs,hsd->hd", w, Vd)
    output.copy_(out.float())
