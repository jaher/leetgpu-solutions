# Phase-2 spec: adder-transformer (LeetGPU #76).
# Batched autoregressive decode of a 2-hidden-unit 10-param transformer,
# 31 prompt tokens + 11 decode steps, full equations fixed by the spec
# (embedding, RMS units, single-head attention with RoPE at omega =
# 2*pi/19, gated carry update, 10-way output head). Reference: fp64
# serial decode (mirrors ref_decode). Tolerance 2e-3 abs + 2e-3 rel.
# Perf batch=100000.
import math
import torch


def _ref_decode(prompts, wf, batch_size):
    w0, w1, q0, q1, v0, a, c, carry, n0w, n1w = [float(x) for x in wf]
    om = 2.0 * math.pi / 19.0
    S2 = math.log(10.0) / (math.sqrt(2.0) * (math.cos(0.3 * om)
                                             - math.cos(0.7 * om)))
    scale = (1.0 / math.sqrt(2.0)) * S2

    def unit_rms(x0, x1):
        return 1.0 / math.sqrt(0.5 * (x0 * x0 + x1 * x1) + 1e-6)

    def silu(x):
        return x / (1.0 + math.exp(-x))

    out = [[0.0] * 10 for _ in range(batch_size * 11)]
    for b in range(batch_size):
        h = [[0.0, 0.0] for _ in range(42)]
        Kc = [[0.0, 0.0] for _ in range(42)]
        Vc = [[0.0, 0.0] for _ in range(42)]
        for pos in range(31):
            d = prompts[b * 31 + pos]
            e0 = w0 - w1 * d * d
            e1 = -float(d)
            inv = unit_rms(e0, e1)
            h0, h1 = e0 * inv, e1 * inv
            qr0, qr1 = h0 * q0, h0 * q1
            kr0, kr1 = h0, 0.0
            vr0, vr1 = h1 * v0, 0.0
            qi = unit_rms(qr0, qr1)
            ki = unit_rms(kr0, kr1)
            q0r, q1r = qr0 * qi, qr1 * qi
            k0r, k1r = kr0 * ki, kr1 * ki
            cs, sn = math.cos(pos * om), math.sin(pos * om)
            Q0, Q1 = q0r * cs - q1r * sn, q0r * sn + q1r * cs
            K0, K1 = k0r * cs - k1r * sn, k0r * sn + k1r * cs
            Kc[pos] = [K0, K1]
            Vc[pos] = [vr0, vr1]
            mx = -1e300
            sc = [0.0] * (pos + 1)
            for t in range(pos + 1):
                s = (Q0 * Kc[t][0] + Q1 * Kc[t][1]) * scale
                sc[t] = s
                if s > mx:
                    mx = s
            denom = 0.0
            at0 = 0.0
            for t in range(pos + 1):
                e = math.exp(sc[t] - mx)
                denom += e
                at0 += e * Vc[t][0]
            at0 /= denom
            f0, f1 = e0, e1 + at0
            mn = unit_rms(f0, f1)
            mh0, mh1 = f0 * mn, f1 * mn
            g0 = mh0 * a + mh1 * c
            g1 = mh0 * (a - c / 1000.0) + mh1 * c
            mix0, mix1 = silu(g0) * mh0, silu(g1) * mh0
            f1 += carry * (mix1 - mix0)
            h[pos] = [f0, f1]
        for step in range(11):
            pos = 31 + step
            f0, f1 = h[pos - 1]
            inv = unit_rms(f0, f1)
            o0, o1 = f0 * inv * n0w, f1 * inv * n1w
            best = 0
            bestv = -1e300
            for d in range(10):
                v = o0 * (w0 - w1 * d * d) + o1 * (-float(d))
                out[b * 11 + step][d] = v
                if v > bestv:
                    bestv = v
                    best = d
            e0 = w0 - w1 * best * best
            e1 = -float(best)
            einv = unit_rms(e0, e1)
            h0, h1 = e0 * einv, e1 * einv
            qr0, qr1 = h0 * q0, h0 * q1
            kr0, kr1 = h0, 0.0
            vr0, vr1 = h1 * v0, 0.0
            qi = unit_rms(qr0, qr1)
            ki = unit_rms(kr0, kr1)
            q0r, q1r = qr0 * qi, qr1 * qi
            k0r, k1r = kr0 * ki, kr1 * ki
            cs, sn = math.cos(pos * om), math.sin(pos * om)
            Q0, Q1 = q0r * cs - q1r * sn, q0r * sn + q1r * cs
            K0, K1 = k0r * cs - k1r * sn, k0r * sn + k1r * cs
            Kc[pos] = [K0, K1]
            Vc[pos] = [vr0, vr1]
            mx = -1e300
            sc = [0.0] * (pos + 1)
            for t in range(pos + 1):
                s = (Q0 * Kc[t][0] + Q1 * Kc[t][1]) * scale
                sc[t] = s
                if s > mx:
                    mx = s
            denom = 0.0
            at0 = 0.0
            for t in range(pos + 1):
                e = math.exp(sc[t] - mx)
                denom += e
                at0 += e * Vc[t][0]
            at0 /= denom
            f0n, f1n = e0, e1 + at0
            mn = unit_rms(f0n, f1n)
            mh0, mh1 = f0n * mn, f1n * mn
            g0 = mh0 * a + mh1 * c
            g1 = mh0 * (a - c / 1000.0) + mh1 * c
            mix0, mix1 = silu(g0) * mh0, silu(g1) * mh0
            f1n += carry * (mix1 - mix0)
            h[pos] = [f0n, f1n]
    return out


def cases():
    cases = []
    # statement example
    p1 = [0] * 31
    p1[1] = 3
    p1[20] = 5
    p2 = [0] * 31
    p2[1] = 9
    p2[2] = 9
    p2[20] = 1
    prompts = torch.tensor(p1 + p2, dtype=torch.int32, device="cuda")
    w = torch.tensor([0.8, -0.05, 1.2, 0.7, 1.5, 0.9, 0.3, 2.0, 1.0, 1.0],
                     device="cuda")
    o = torch.full((2, 11, 10), 777.0, device="cuda")
    cases.append((prompts, o, w, 2))
    # single batch
    p = [0] * 31
    p[1] = 7
    p[20] = 2
    prompts = torch.tensor(p, dtype=torch.int32, device="cuda")
    w = torch.tensor([0.5, -0.02, 1.0, 0.5, 1.0, 1.0, 0.5, 1.0, 0.8, 1.2],
                     device="cuda")
    o = torch.full((1, 11, 10), 777.0, device="cuda")
    cases.append((prompts, o, w, 1))
    # random batch of 100
    g = torch.Generator(device="cuda").manual_seed(61)
    B = 100
    prompts = torch.zeros(B, 31, dtype=torch.int32, device="cuda")
    mask = torch.rand(B, 31, device="cuda", generator=g) < 0.4
    digits = torch.randint(0, 10, (B, 31), device="cuda", generator=g)
    prompts = torch.where(mask, digits, torch.zeros_like(prompts)).view(-1).int()
    w = torch.tensor([0.8, -0.05, 1.2, 0.7, 1.5, 0.9, 0.3, 2.0, 1.0, 1.0],
                     device="cuda")
    o = torch.full((B, 11, 10), 777.0, device="cuda")
    cases.append((prompts, o, w, B))
    return cases


def check(args):
    prompts, o, w, batch_size = args
    pl = prompts.cpu().tolist()
    wl = w.cpu().tolist()
    ref = _ref_decode(pl, wl, batch_size)
    ref_t = torch.tensor(ref, device=o.device).view(batch_size, 11, 10)
    diff = (o - ref_t).abs()
    tol = 2e-3 + 2e-3 * ref_t.abs()
    return bool((diff <= tol).all().item())
