# Fused MoE SwiGLU Layer (LeetGPU #130, hard) — Triton.
# Two kernels over per-(t,k) pairs (the MoE scratch granularity rule:
# any per-token intermediate of an expert computation is indexed by the
# (token, expert) PAIR — tokens with K > 1 run through experts
# concurrently):
#   gu_kernel: thread per (t, k, i) — fp64 dots of x[t] with the
#     expert's gate/up COLUMNS (wg[e][h, i] layout (E, H, I)), SwiGLU,
#     hid[pair, i].
#   down_kernel: thread per (t, h) — fp64 dot of hid[pair] with
#     wdown[e][i, h] per k, weighted by topk_weights, accumulated over
#     k, output[t, h].
import torch
import triton
import triton.language as tl


@triton.jit
def _gu_kernel(x_ptr, ids_ptr, wg_ptr, wu_ptr, hid_ptr,
               T, H, I, K, BLOCK_H: tl.constexpr):
    t = tl.program_id(0)
    k = tl.program_id(1)
    i = tl.program_id(2)
    e = tl.load(ids_ptr + t * K + k).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_H)
    hm = offs_h < H
    xv = tl.load(x_ptr + t * H + offs_h, mask=hm, other=0.0).to(tl.float64)
    # column i of expert e's (H, I) gate/up matrices
    gv = tl.load(wg_ptr + (e * H + offs_h) * I + i, mask=hm,
                 other=0.0).to(tl.float64)
    uv = tl.load(wu_ptr + (e * H + offs_h) * I + i, mask=hm,
                 other=0.0).to(tl.float64)
    g = tl.sum(xv * gv, axis=0)
    u = tl.sum(xv * uv, axis=0)
    # SiLU(g) * u = g * sigmoid(g) * u
    sig = 1.0 / (1.0 + tl.exp(-g))
    hid = g * sig * u
    tl.store(hid_ptr + (t * K + k) * I + i, hid)


@triton.jit
def _down_kernel(hid_ptr, ids_ptr, ws_ptr, wd_ptr, o_ptr,
                 T, H, I, K, BLOCK_I: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1)
    offs_i = tl.arange(0, BLOCK_I)
    im = offs_i < I
    acc = tl.zeros((), dtype=tl.float64)
    for k in range(0, K):
        e = tl.load(ids_ptr + t * K + k).to(tl.int64)
        w = tl.load(ws_ptr + t * K + k).to(tl.float64)
        hv = tl.load(hid_ptr + (t * K + k) * I + offs_i, mask=im,
                     other=0.0).to(tl.float64)
        # column h of expert e's (I, H) down matrix
        dv = tl.load(wd_ptr + (e * I + offs_i) * H + h, mask=im,
                     other=0.0).to(tl.float64)
        acc += w * tl.sum(hv * dv, axis=0)
    tl.store(o_ptr + t * H + h, acc.to(tl.float32))


def solve(x, topk_ids, topk_weights, w_gate, w_up, w_down, output,
          T, H, I, E, K):
    ids = topk_ids.to(torch.int32).contiguous()
    ws = topk_weights.contiguous()
    xw = x.contiguous()
    wg = w_gate.contiguous()
    wu = w_up.contiguous()
    wd = w_down.contiguous()
    hid = torch.empty(T * K, I, device=x.device, dtype=torch.float32)
    BH = triton.next_power_of_2(H)
    BI = triton.next_power_of_2(I)
    _gu_kernel[(T, K, I)](xw, ids, wg, wu, hid, T, H, I, K, BH)
    _down_kernel[(T, H)](hid, ids, ws, wd, output, T, H, I, K, BI)
