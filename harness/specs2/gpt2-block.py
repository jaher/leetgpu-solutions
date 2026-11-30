# Phase-2 spec: gpt2-block (LeetGPU #74, hard).
# Pre-norm GPT-2 decoder block: LN1 -> QKV -> 12-head NON-causal SDPA
# (dk=64, scale 0.125) -> attn proj -> +residual -> LN2 ->
# fc + GELU(tanh) -> proj -> +residual. Weight packing per the
# statement table (offsets below). LN eps 1e-5, GELU tanh approx.
# fp32 I/O, fp64 ref (mirrors the CUDA harness), tol 2e-3 + 2e-3.
import torch

C, H, DK, F = 768, 12, 64, 3072
W_G1, W_B1 = 0, 768
W_WQKV, W_BQKV = 1536, 1771008
W_WATTN, W_BATTN = 1773312, 2363136
W_G2, W_B2 = 2363904, 2364672
W_WFC, W_BFC = 2365440, 4724736
W_WPROJ, W_BPROJ = 4727808, 7087104
W_TOTAL = 7087872


def _gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 *
                                       (x + 0.044715 * x ** 3)))


def _ln(z, w, goff):
    mu = z.mean(dim=-1, keepdim=True)
    var = ((z - mu) ** 2).mean(dim=-1, keepdim=True)
    rstd = 1.0 / torch.sqrt(var + 1e-5)
    return (z - mu) * rstd * w[goff:goff + C].double() + \
        w[goff + C:goff + 2 * C].double()


def _matmul_bias(inmat, K, N, w, woff):
    Wm = w[woff:woff + K * N].double().view(K, N)
    b = w[woff + K * N:woff + K * N + N].double()
    return inmat @ Wm + b


def _reference(x, w, T):
    xd = x.double()
    wd = w.double()
    xhat = _ln(xd, wd, W_G1)
    qkv = _matmul_bias(xhat, C, 3 * C, wd, W_WQKV)     # (T, 2304)
    attn = torch.zeros(T, C, dtype=torch.float64, device="cuda")
    for h in range(H):
        off = h * DK
        Q = qkv[:, off:off + DK]
        K = qkv[:, C + off:C + off + DK]
        V = qkv[:, 2 * C + off:2 * C + off + DK]
        P = torch.softmax(Q @ K.t() * 0.125, dim=-1)
        attn[:, off:off + DK] = P @ V
    proj = _matmul_bias(attn, C, C, wd, W_WATTN)
    x1 = xd + proj
    xhat2 = _ln(x1, wd, W_G2)
    fcn = _matmul_bias(xhat2, C, F, wd, W_WFC)
    fcg = _gelu(fcn)
    proj2 = _matmul_bias(fcg, F, C, wd, W_WPROJ)
    return x1 + proj2


def _make_case(T, xgen, wgen, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if xgen == "ud":
        x = torch.rand(T, C, device="cuda", generator=g) * 2 - 1
    else:
        x = torch.rand(T, C, device="cuda", generator=g) * 2 - 1
        x = x * 4 + 12
    w = torch.randn(W_TOTAL, device="cuda", generator=g) * 0.15
    if wgen == "ln-identity":
        w[W_G1:W_G1 + C] = 1.0
        w[W_B1:W_B1 + C] = 0.0
        w[W_G2:W_G2 + C] = 1.0
        w[W_B2:W_B2 + C] = 0.0
    out = torch.full((T, C), 777.0, device="cuda")
    return (x, w, out, T)


def cases():
    cases = []
    cases.append(_make_case(4, "ud", "ln-identity", 74))
    cases.append(_make_case(1, "ud", "ln-identity", 75))
    cases.append(_make_case(64, "offset", "raw", 76))
    cases.append(_make_case(256, "ud", "ln-identity", 77))
    cases.append(_make_case(512, "ud", "ln-identity", 78))
    return cases


def check(args):
    x, w, out, T = args
    ref = _reference(x, w, T)
    return torch.allclose(out, ref.float(), atol=2e-3, rtol=2e-3)
