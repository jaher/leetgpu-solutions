# Adder Transformer inference (LeetGPU #76) — Triton on the GB10.
# One program per batch element; the autoregressive decode is a scalar
# fp64 loop inside the kernel (42 positions, single-head attention over
# a per-batch KV cache in global scratch). All math fp64 (matches the
# reference class; tolerance 2e-3). Batch axis = grid (perf shape
# batch=100k, ~2k flops per element).
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _decode_kernel(p_ptr, w_ptr, o_ptr, kc_ptr, vc_ptr, B,
                   OM: tl.constexpr, SCALE: tl.constexpr):
    b = tl.program_id(0)
    w0 = tl.load(w_ptr + 0).to(tl.float64)
    w1 = tl.load(w_ptr + 1).to(tl.float64)
    q0 = tl.load(w_ptr + 2).to(tl.float64)
    q1 = tl.load(w_ptr + 3).to(tl.float64)
    v0 = tl.load(w_ptr + 4).to(tl.float64)
    a = tl.load(w_ptr + 5).to(tl.float64)
    c = tl.load(w_ptr + 6).to(tl.float64)
    carry = tl.load(w_ptr + 7).to(tl.float64)
    n0w = tl.load(w_ptr + 8).to(tl.float64)
    n1w = tl.load(w_ptr + 9).to(tl.float64)
    # h cache (prev hidden state for step inputs): we only need
    # h[pos-1] for the decode steps, kept as scalars between iterations.
    prev0 = tl.full((), 0.0, tl.float64)
    prev1 = tl.full((), 0.0, tl.float64)
    for pos in range(0, 42):
        is_prompt = pos < 31
        # --- token embedding ---
        if is_prompt:
            d = tl.load(p_ptr + b * 31 + pos).to(tl.float64)
            e0 = w0 - w1 * d * d
            e1 = -d
        else:
            # argmax over the 10 logits of the previous hidden state
            inv = 1.0 / tl.sqrt(0.5 * (prev0 * prev0 + prev1 * prev1) + 1e-6)
            o0 = prev0 * inv * n0w
            o1 = prev1 * inv * n1w
            best = 0.0
            bestv = -1e300
            for dd in range(0, 10):
                v = o0 * (w0 - w1 * dd * dd) + o1 * (-dd * 1.0)
                if v > bestv:
                    bestv = v
                    best = dd * 1.0
                tl.store(o_ptr + (b * 11 + (pos - 31)) * 10 + dd, v)
            e0 = w0 - w1 * best * best
            e1 = (-best).to(tl.float64)
        inv = 1.0 / tl.sqrt(0.5 * (e0 * e0 + e1 * e1) + 1e-6)
        h0 = e0 * inv
        h1 = e1 * inv
        qr0 = h0 * q0
        qr1 = h0 * q1
        kr0 = h0
        kr1 = 0.0
        vr0 = h1 * v0
        vr1 = 0.0
        qi = 1.0 / tl.sqrt(0.5 * (qr0 * qr0 + qr1 * qr1) + 1e-6)
        ki = 1.0 / tl.sqrt(0.5 * (kr0 * kr0 + kr1 * kr1) + 1e-6)
        q0r = qr0 * qi
        q1r = qr1 * qi
        k0r = kr0 * ki
        k1r = kr1 * ki
        cs = tl.cos(pos * OM)
        sn = tl.sin(pos * OM)
        Q0 = q0r * cs - q1r * sn
        Q1 = q0r * sn + q1r * cs
        K0 = k0r * cs - k1r * sn
        K1 = k0r * sn + k1r * cs
        tl.store(kc_ptr + (b * 42 + pos) * 2 + 0, K0)
        tl.store(kc_ptr + (b * 42 + pos) * 2 + 1, K1)
        tl.store(vc_ptr + (b * 42 + pos) * 2 + 0, vr0)
        tl.store(vc_ptr + (b * 42 + pos) * 2 + 1, vr1)
        # attention over Kc[0..pos]
        mx = tl.full((), -1e300, tl.float64)
        # pass 1: max
        for t in range(0, pos + 1):
            kt0 = tl.load(kc_ptr + (b * 42 + t) * 2 + 0)
            kt1 = tl.load(kc_ptr + (b * 42 + t) * 2 + 1)
            s = (Q0 * kt0 + Q1 * kt1) * SCALE
            if s > mx:
                mx = s
        denom = tl.full((), 0.0, tl.float64)
        at0 = tl.full((), 0.0, tl.float64)
        for t in range(0, pos + 1):
            kt0 = tl.load(kc_ptr + (b * 42 + t) * 2 + 0)
            kt1 = tl.load(kc_ptr + (b * 42 + t) * 2 + 1)
            vt0 = tl.load(vc_ptr + (b * 42 + t) * 2 + 0)
            e = tl.exp((Q0 * kt0 + Q1 * kt1) * SCALE - mx)
            denom += e
            at0 += e * vt0
        at0 = at0 / denom
        f0 = e0
        f1 = e1 + at0
        mn = 1.0 / tl.sqrt(0.5 * (f0 * f0 + f1 * f1) + 1e-6)
        mh0 = f0 * mn
        mh1 = f1 * mn
        g0 = mh0 * a + mh1 * c
        g1 = mh0 * (a - c / 1000.0) + mh1 * c
        mix0 = g0 / (1.0 + tl.exp(-g0)) * mh0
        mix1 = g1 / (1.0 + tl.exp(-g1)) * mh0
        f1 = f1 + carry * (mix1 - mix0)
        prev0 = f0
        prev1 = f1


def solve(prompts: torch.Tensor, output: torch.Tensor,
          weights: torch.Tensor, batch_size: int):
    dev = prompts.device
    B = batch_size
    kc = torch.empty(B, 42, 2, device=dev, dtype=torch.float64)
    vc = torch.empty(B, 42, 2, device=dev, dtype=torch.float64)
    om = 2.0 * math.pi / 19.0
    S2 = math.log(10.0) / (math.sqrt(2.0) * (math.cos(0.3 * om)
                                             - math.cos(0.7 * om)))
    scale = (1.0 / math.sqrt(2.0)) * S2
    _decode_kernel[(B,)](prompts.int(), weights.double(), output.view(-1),
                         kc, vc, B, OM=om, SCALE=scale, num_warps=1)
