# Phase-2 spec: llama-transformer-block (LeetGPU #93, hard).
# Pre-norm Llama block: RMSNorm (eps 1e-5, no bias) -> GQA projections
# (8Q/2KV heads, dk=64, weights (out,in) row-major, no biases) ->
# RoPE (pairs (c, c+32) WITHIN each 64-wide head, cos/sin (T,32)) ->
# causal GQA attention (K/V repeated 4x) -> W_O -> +res ->
# RMSNorm2 -> SwiGLU FFN (gate/up 1408, down 512) -> +res.
# fp32 I/O, fp64 ref (mirrors the CUDA harness), tol 2e-3 + 2e-3.
import torch

C, DK, NQ, NKV, F, HALF = 512, 64, 8, 2, 1408, 32
L_W1, L_WQ, L_WK, L_WV = 0, 512, 262656, 328192
L_WO, L_W2 = 393728, 655872
L_WGATE, L_WUP, L_WDOWN = 656384, 1377280, 2098176
L_TOTAL = 2819072


def _rope(qk, T, cols):
    # pairs (c, c+32) WITHIN each 64-wide head
    out = qk.clone()
    for hb in range(cols // (2 * HALF)):
        base = hb * 2 * HALF
        a = qk[:, base:base + HALF]
        b = qk[:, base + HALF:base + 2 * HALF]
        out[:, base:base + HALF] = a * COS - b * SIN
        out[:, base + HALF:base + 2 * HALF] = a * SIN + b * COS
    return out


def _reference(x, w, cost, sint, T):
    xd = x.double()
    wd = w.double()
    cd = cost.double()
    sd = sint.double()

    def rmsnorm(z, woff):
        ms = (z ** 2).mean(dim=-1, keepdim=True)
        rstd = 1.0 / torch.sqrt(ms + 1e-5)
        return z * rstd * wd[woff:woff + C]

    def mmtb(inmat, N, woff):
        # W (N, K) row-major; out = in @ W^T
        Wm = wd[woff:woff + N * inmat.shape[1]].view(N, inmat.shape[1])
        return inmat @ Wm.t()

    global COS, SIN
    COS, SIN = cd, sd
    xhat = rmsnorm(xd, L_W1)
    q = mmtb(xhat, NQ * DK, L_WQ)          # (T, 512)
    k = mmtb(xhat, NKV * DK, L_WK)         # (T, 128)
    v = mmtb(xhat, NKV * DK, L_WV)
    q = _rope(q, T, NQ * DK)
    k = _rope(k, T, NKV * DK)
    attn = torch.zeros(T, C, dtype=torch.float64, device="cuda")
    for hq in range(NQ):
        hkv = hq // 4
        Q = q[:, hq * DK:(hq + 1) * DK]
        K = k[:, hkv * DK:(hkv + 1) * DK]
        V = v[:, hkv * DK:(hkv + 1) * DK]
        S = Q @ K.t() * 0.125
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool,
                                     device="cuda"))
        S = S.masked_fill(~mask, float("-inf"))
        P = torch.softmax(S, dim=-1)
        attn[:, hq * DK:(hq + 1) * DK] = P @ V
    proj = mmtb(attn, C, L_WO)
    x1 = xd + proj
    xhat2 = rmsnorm(x1, L_W2)
    gate = mmtb(xhat2, F, L_WGATE)
    up = mmtb(xhat2, F, L_WUP)
    h = gate / (1.0 + torch.exp(-gate)) * up
    p2 = mmtb(h, C, L_WDOWN)
    return x1 + p2


def _fill_rope(T, gen):
    t = torch.arange(T, device="cuda", dtype=torch.float64)
    c = torch.arange(32, device="cuda", dtype=torch.float64)
    theta = torch.pow(10000.0, -2.0 * c / 64.0)[None, :] * t[:, None]
    return torch.cos(theta).float(), torch.sin(theta).float()


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(93)
    for T, kind in [(4, "plain"), (1, "plain"), (64, "offset"),
                    (256, "plain"), (512, "plain")]:
        if kind == "plain":
            x = torch.rand(T, C, device="cuda", generator=g) * 2 - 1
            w = torch.randn(L_TOTAL, device="cuda", generator=g) * 0.1
            w[L_W1:L_W1 + C] = 1.0
            w[L_W2:L_W2 + C] = 1.0
        else:
            x = torch.rand(T, C, device="cuda", generator=g) * 2 - 1
            x = x * 4 + 12
            w = torch.randn(L_TOTAL, device="cuda", generator=g) * 0.1
            w[L_W1:L_W1 + C] = 0.5 + torch.randint(
                0, 100, (C,), device="cuda", generator=g).float() / 100
            w[L_W2:L_W2 + C] = 0.5 + torch.randint(
                0, 100, (C,), device="cuda", generator=g).float() / 100
        cos_t, sin_t = _fill_rope(T, g)
        out = torch.full((T, C), 777.0, device="cuda")
        cases.append((x, w, cos_t, sin_t, out, T))
    return cases


def check(args):
    x, w, cost, sint, out, T = args
    ref = _reference(x, w, cost, sint, T)
    return torch.allclose(out, ref.float(), atol=2e-3, rtol=2e-3)
