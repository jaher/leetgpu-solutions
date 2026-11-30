# Adder Transformer inference (LeetGPU #76) — pure PyTorch (no custom
# CUDA) on the GB10. One thread-worth of work per batch element, batched
# into tensors: the whole decode (31 prompt tokens + 11 steps, 2-wide
# hidden state, single-head attention over the KV cache with RoPE,
# gated carry) is expressed with fp64 tensor ops per token position.
# The serial position loop stays (autoregressive dependency); the batch
# axis is fully vectorized. fp64 throughout (matches the reference
# class; tolerance 2e-3). Output via copy_.
import math
import torch


def solve(prompts: torch.Tensor, output: torch.Tensor,
          weights: torch.Tensor, batch_size: int):
    dev = prompts.device
    w0, w1, q0, q1, v0, a, c, carry, n0w, n1w = [weights[i].double()
                                                 for i in range(10)]
    om = 2.0 * math.pi / 19.0
    S2 = math.log(10.0) / (math.sqrt(2.0) * (math.cos(0.3 * om)
                                             - math.cos(0.7 * om)))
    scale = (1.0 / math.sqrt(2.0)) * S2

    def unit_rms2(x0, x1):
        return 1.0 / torch.sqrt(0.5 * (x0 * x0 + x1 * x1) + 1e-6)

    def silu(x):
        return x / (1.0 + torch.exp(-x))

    B = batch_size
    d = prompts.view(B, 31).long()
    # prompt embeddings e(d) = [w0 - w1*d^2, -d]
    e0 = w0 - w1 * d.double() * d.double()          # (B, 31)
    e1 = -d.double()
    h = torch.zeros(B, 42, 2, dtype=torch.float64, device=dev)
    h[:, :31, 0] = e0
    h[:, :31, 1] = e1
    Kc = torch.zeros(B, 42, 2, dtype=torch.float64, device=dev)
    Vc = torch.zeros(B, 42, 2, dtype=torch.float64, device=dev)
    pos_range = torch.arange(31, device=dev, dtype=torch.float64)
    # prompt pass (per position — causal)
    for pos in range(31):
        inv = unit_rms2(h[:, pos, 0], h[:, pos, 1])
        h0 = h[:, pos, 0] * inv
        h1 = h[:, pos, 1] * inv
        qr0, qr1 = h0 * q0, h0 * q1
        kr0, kr1 = h0, torch.zeros_like(h0)
        vr0, vr1 = h1 * v0, torch.zeros_like(h0)
        qi = unit_rms2(qr0, qr1)
        ki = unit_rms(kr0, kr1) if False else unit_rms2(kr0, kr1)
        q0r, q1r = qr0 * qi, qr1 * qi
        k0r, k1r = kr0 * ki, kr1 * ki
        cs = math.cos(pos * om)
        sn = math.sin(pos * om)
        Q0, Q1 = q0r * cs - q1r * sn, q0r * sn + q1r * cs
        K0, K1 = k0r * cs - k1r * sn, k0r * sn + k1r * cs
        Kc[:, pos, 0] = K0
        Kc[:, pos, 1] = K1
        Vc[:, pos, 0] = vr0
        Vc[:, pos, 1] = vr1
        s = (Q0.unsqueeze(1) * Kc[:, :pos + 1, 0]
             + Q1.unsqueeze(1) * Kc[:, :pos + 1, 1]) * scale  # (B, pos+1)
        p = torch.softmax(s, dim=1)
        at0 = (p * Vc[:, :pos + 1, 0]).sum(dim=1)
        f0 = e0[:, pos]
        f1 = e1[:, pos] + at0
        mn = unit_rms2(f0, f1)
        mh0, mh1 = f0 * mn, f1 * mn
        g0 = mh0 * a + mh1 * c
        g1 = mh0 * (a - c / 1000.0) + mh1 * c
        mix0, mix1 = silu(g0) * mh0, silu(g1) * mh0
        f1 = f1 + carry * (mix1 - mix0)
        h[:, pos, 0] = f0
        h[:, pos, 1] = f1
    # decode steps
    out_logits = torch.zeros(B, 11, 10, dtype=torch.float64, device=dev)
    dcol = torch.arange(10, device=dev, dtype=torch.float64)
    emb = torch.stack([w0 - w1 * dcol * dcol, -dcol], dim=-1)  # (10, 2)
    for step in range(11):
        pos = 31 + step
        f0, f1 = h[:, pos - 1, 0], h[:, pos - 1, 1]
        inv = unit_rms2(f0, f1)
        o0, o1 = f0 * inv * n0w, f1 * inv * n1w
        logits = o0.unsqueeze(1) * emb[:, 0].unsqueeze(0) \
            + o1.unsqueeze(1) * emb[:, 1].unsqueeze(0)          # (B, 10)
        out_logits[:, step, :] = logits
        best = logits.argmax(dim=1)                              # (B,)
        e0n = w0 - w1 * best.double() * best.double()
        e1n = -best.double()
        einv = unit_rms2(e0n, e1n)
        h0 = e0n * einv
        h1 = e1n * einv
        qr0, qr1 = h0 * q0, h0 * q1
        kr0, kr1 = h0, torch.zeros_like(h0)
        vr0, vr1 = h1 * v0, torch.zeros_like(h0)
        qi = unit_rms2(qr0, qr1)
        ki = unit_rms2(kr0, kr1)
        q0r, q1r = qr0 * qi, qr1 * qi
        k0r, k1r = kr0 * ki, kr1 * ki
        cs = math.cos(pos * om)
        sn = math.sin(pos * om)
        Q0, Q1 = q0r * cs - q1r * sn, q0r * sn + q1r * cs
        K0, K1 = k0r * cs - k1r * sn, k0r * sn + k1r * cs
        Kc[:, pos, 0] = K0
        Kc[:, pos, 1] = K1
        Vc[:, pos, 0] = vr0
        Vc[:, pos, 1] = vr1
        s = (Q0.unsqueeze(1) * Kc[:, :pos + 1, 0]
             + Q1.unsqueeze(1) * Kc[:, :pos + 1, 1]) * scale
        p = torch.softmax(s, dim=1)
        at0 = (p * Vc[:, :pos + 1, 0]).sum(dim=1)
        f0n = e0n
        f1n = e1n + at0
        mn = unit_rms2(f0n, f1n)
        mh0, mh1 = f0n * mn, f1n * mn
        g0 = mh0 * a + mh1 * c
        g1 = mh0 * (a - c / 1000.0) + mh1 * c
        mix0, mix1 = silu(g0) * mh0, silu(g1) * mh0
        f1n = f1n + carry * (mix1 - mix0)
        h[:, pos, 0] = f0n
        h[:, pos, 1] = f1n
    output.copy_(out_logits.float().view(batch_size, 11, 10))
