# Phase-2 spec: attention-with-sinks (LeetGPU #112, medium).
# StreamingLLM attention: query i attends key j iff (j <= i) AND
# (j < num_sinks OR j >= i - window_size + 1). Softmax over allowed
# keys only; output_i = Σ_j p_ij V_j. Q/K/V (M, d) fp32, values in
# [-1, 1]. fp64 reference (mirrors the CUDA harness, tol 1e-3 here —
# CUDA used 1e-5 but the P2 chain is fp64 vs fp32-out). Cases: the
# statement example (hand-checked), M=1, num_sinks=M (all causal),
# window covering everything, window=1, d=128 max, moderate M=512.
import torch


def _reference(Q, K, V, ns, ws, M, d):
    Qd, Kd, Vd = Q.double(), K.double(), V.double()
    S = Qd @ Kd.t() / (d ** 0.5)                     # (M, M)
    idx = torch.arange(M, device=Q.device)
    jle_i = idx[None, :] <= idx[:, None]             # causal j <= i
    is_sink = idx[None, :] < ns                      # j < num_sinks
    in_win = idx[None, :] >= (idx[:, None] - ws + 1)
    allowed = jle_i & (is_sink | in_win)
    S = S.masked_fill(~allowed, float("-inf"))
    P = torch.softmax(S, dim=-1)                     # rows with >=1 allowed
    return P @ Vd


def _case(Q, K, V, ns, ws, M, d):
    out = torch.full((M, d), 777.0, device="cuda")
    return (Q, K, V, ns, ws, out, M, d)


def cases():
    cases = []
    # statement example: identity Q/K, ramp V, ns=1 ws=2
    Q = torch.eye(4, device="cuda")
    K = torch.eye(4, device="cuda")
    V = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.],
                      [9., 10., 11., 12.], [13., 14., 15., 16.]], device="cuda")
    cases.append(_case(Q, K, V, 1, 2, 4, 4))
    g = torch.Generator(device="cuda").manual_seed(112)
    # M=1: only key 0 allowed (sink AND causal)
    M, d = 1, 8
    cases.append(_case(torch.randn(M, d, device="cuda", generator=g),
                       torch.randn(M, d, device="cuda", generator=g),
                       torch.randn(M, d, device="cuda", generator=g), 1, 1, M, d))
    # num_sinks = M: every causal key is a sink (plain causal attn)
    M, d = 16, 16
    cases.append(_case(torch.rand(M, d, device="cuda", generator=g) * 2 - 1,
                       torch.rand(M, d, device="cuda", generator=g) * 2 - 1,
                       torch.rand(M, d, device="cuda", generator=g) * 2 - 1,
                       M, 3, M, d))
    # window covers everything: ws = M -> plain causal
    M, d = 12, 32
    cases.append(_case(torch.rand(M, d, device="cuda", generator=g) * 2 - 1,
                       torch.rand(M, d, device="cuda", generator=g) * 2 - 1,
                       torch.rand(M, d, device="cuda", generator=g) * 2 - 1,
                       2, M, M, d))
    # window = 1: only self + sinks
    M, d = 16, 16
    cases.append(_case(torch.rand(M, d, device="cuda", generator=g) * 2 - 1,
                       torch.rand(M, d, device="cuda", generator=g) * 2 - 1,
                       torch.rand(M, d, device="cuda", generator=g) * 2 - 1,
                       4, 1, M, d))
    # d = 128 (max), moderate M
    M, d = 64, 128
    cases.append(_case(torch.rand(M, d, device="cuda", generator=g) * 2 - 1,
                       torch.rand(M, d, device="cuda", generator=g) * 2 - 1,
                       torch.rand(M, d, device="cuda", generator=g) * 2 - 1,
                       4, 16, M, d))
    # moderate M=512, ns=4, ws=32
    M, d = 512, 64
    cases.append(_case(torch.rand(M, d, device="cuda", generator=g) * 2 - 1,
                       torch.rand(M, d, device="cuda", generator=g) * 2 - 1,
                       torch.rand(M, d, device="cuda", generator=g) * 2 - 1,
                       4, 32, M, d))
    return cases


def check(args):
    Q, K, V, ns, ws, out, M, d = args
    want = _reference(Q, K, V, ns, ws, M, d)
    got = out.double()
    ok = torch.allclose(got, want, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(got).any()
    return bool(ok)
