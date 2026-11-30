# FP8 Block-Scaled GEMM (LeetGPU #140, hard) — PyTorch.
# y[m,n] = Σ_k e4m3(x_q[m,k])·x_scales[m,k//128] · e4m3(w_q[n,k])·
# w_scales[n,k//128]. E4M3 decode via float8_e4m3fn → fp32; scales
# broadcast per 128-block; fp64 accumulate; fp16 out.
import torch


def solve(x_q, w_q, x_scales, w_scales, y, M, N, K):
    xd = x_q.float().double()
    wd = w_q.float().double()
    xs_full = x_scales.double().repeat_interleave(128, dim=1)
    ws_full = w_scales.double().repeat_interleave(128, dim=1)
    y.copy_((xd * xs_full) @ (wd * ws_full).t()).half()
