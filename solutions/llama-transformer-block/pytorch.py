# Llama transformer block (LeetGPU #93, hard) — PyTorch on the GB10.
# Pre-norm: RMSNorm (eps 1e-5) -> Q/K/V projections (weights (out,in)
# row-major => in @ W^T) -> RoPE (pairs (c, c+32) WITHIN each 64-wide
# head) -> causal GQA (K/V repeated 4x) -> W_O -> +res -> RMSNorm2 ->
# SwiGLU (gate 1408, up 1408, down 512) -> +res. fp64, downcast once.
import torch

C, DK, NQ, NKV, F, HALF = 512, 64, 8, 2, 1408, 32
L_W1, L_WQ, L_WK, L_WV = 0, 512, 262656, 328192
L_WO, L_W2 = 393728, 655872
L_WGATE, L_WUP, L_WDOWN = 656384, 1377280, 2098176


def solve(x: torch.Tensor, weights: torch.Tensor, cos: torch.Tensor,
          sin: torch.Tensor, output: torch.Tensor, seq_len: int):
    T = seq_len
    xd = x.double()
    wd = weights.double()
    cd, sd = cos.double(), sin.double()

    def rmsnorm(z, woff):
        ms = (z ** 2).mean(dim=-1, keepdim=True)
        rstd = 1.0 / torch.sqrt(ms + 1e-5)
        return z * rstd * wd[woff:woff + C]

    def mmtb(inmat, N, woff):
        Wm = wd[woff:woff + N * inmat.shape[1]].view(N, inmat.shape[1])
        return inmat @ Wm.t()

    def rope(qk, cols):
        out = qk.clone()
        for hb in range(cols // (2 * HALF)):
            base = hb * 2 * HALF
            a = qk[:, base:base + HALF]
            b = qk[:, base + HALF:base + 2 * HALF]
            out[:, base:base + HALF] = a * cd - b * sd
            out[:, base + HALF:base + 2 * HALF] = a * sd + b * cd
        return out

    xhat = rmsnorm(xd, L_W1)
    q = rope(mmtb(xhat, NQ * DK, L_WQ), NQ * DK)
    k = rope(mmtb(xhat, NKV * DK, L_WV), NKV * DK)
    k = rope(mmtb(xhat, NKV * DK, L_WK), NKV * DK)
    v = mmtb(xhat, NKV * DK, L_WV)
    attn = torch.zeros(T, C, dtype=torch.float64, device="cuda")
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device="cuda"))
    for hq in range(NQ):
        hkv = hq // 4
        Q = q[:, hq * DK:(hq + 1) * DK]
        K = k[:, hkv * DK:(hkv + 1) * DK]
        V = v[:, hkv * DK:(hkv + 1) * DK]
        S = (Q @ K.t() * 0.125).masked_fill(~mask, float("-inf"))
        P = torch.softmax(S, dim=-1)
        attn[:, hq * DK:(hq + 1) * DK] = P @ V
    proj = mmtb(attn, C, L_WO)
    x1 = xd + proj
    xhat2 = rmsnorm(x1, L_W2)
    gate = mmtb(xhat2, F, L_WGATE)
    up = mmtb(xhat2, F, L_WUP)
    h = gate / (1.0 + torch.exp(-gate)) * up
    p2 = mmtb(h, C, L_WDOWN)
    output.copy_((x1 + p2).float())
