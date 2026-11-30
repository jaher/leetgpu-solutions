# Phase-2 spec: int8-kv-cache-attention (LeetGPU #96, medium).
# Decode-phase MHA over an int8 KV cache: single query per head.
#   scores[h,s] = (Q[h] · (K_int8[h,s,:] * k_scale[h,s])) / sqrt(D)
#   weights     = softmax over s
#   output[h,d] = Σ_s weights[h,s] * (V_int8[h,s,d] * v_scale[h,s])
# Q (H,D) fp32; K/V int8 (H,S,D); k/v_scale (H,S) fp32 (positive).
# fp64 reference (mirrors the CUDA harness), tol 1e-3. Cases: the
# statement example (hand-checked 5,6,7,8), H=1 S=1 D=8, a full-range
# int8 case (values at ±127/±128), H=64 edge, D=256 max, and the perf
# shape scaled down plus a moderate one.
import math
import torch


def _reference(Q, K8, V8, k_scale, v_scale, H, S, D):
    Qd = Q.double()
    Kd = K8.double() * k_scale.double()[:, :, None]   # (H, S, D)
    Vd = V8.double() * v_scale.double()[:, :, None]
    scores = torch.einsum("hd,hsd->hs", Qd, Kd) / math.sqrt(D)
    w = torch.softmax(scores, dim=-1)                 # (H, S)
    return torch.einsum("hs,hsd->hd", w, Vd)


def _case(Q, K8, V8, ks, vs, H, S, D):
    out = torch.full((H, D), 777.0, device="cuda")
    return (Q, K8, V8, ks, vs, out, H, S, D)


def cases():
    cases = []
    # statement example: H=1, S=3, D=4 — expect [5, 6, 7, 8]
    Q = torch.tensor([[1., 1., 1., 1.]], device="cuda")
    K8 = torch.tensor([[[10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0]]],
                      dtype=torch.int8, device="cuda")
    V8 = torch.tensor([[[10, 20, 30, 40], [50, 60, 70, 80],
                        [90, 100, 110, 120]]], dtype=torch.int8, device="cuda")
    ks = torch.tensor([[0.1, 0.1, 0.1]], device="cuda")
    vs = torch.tensor([[0.1, 0.1, 0.1]], device="cuda")
    cases.append(_case(Q, K8, V8, ks, vs, 1, 3, 4))
    g = torch.Generator(device="cuda").manual_seed(96)
    # H=1, S=1, D=8: softmax over a single key -> V_float[0] exactly
    H, S, D = 1, 1, 8
    Q = torch.randn(H, D, device="cuda", generator=g)
    K8 = torch.randint(-128, 128, (H, S, D), device="cuda",
                       generator=g, dtype=torch.int8)
    V8 = torch.randint(-128, 128, (H, S, D), device="cuda",
                       generator=g, dtype=torch.int8)
    ks = torch.rand(H, S, device="cuda", generator=g) * 0.5 + 0.01
    vs = torch.rand(H, S, device="cuda", generator=g) * 0.5 + 0.01
    cases.append(_case(Q, K8, V8, ks, vs, H, S, D))
    # full-range int8: values pinned to ±127/±128 where int8 allows
    H, S, D = 2, 16, 16
    Q = torch.randn(H, D, device="cuda", generator=g)
    K8 = torch.zeros(H, S, D, dtype=torch.int8, device="cuda")
    V8 = torch.zeros(H, S, D, dtype=torch.int8, device="cuda")
    K8[:, ::2, :] = 127
    K8[:, 1::2, :] = -128
    V8[:, ::2, :] = -128
    V8[:, 1::2, :] = 127
    ks = torch.rand(H, S, device="cuda", generator=g) * 0.1 + 0.001
    vs = torch.rand(H, S, device="cuda", generator=g) * 0.1 + 0.001
    cases.append(_case(Q, K8, V8, ks, vs, H, S, D))
    # H=64 (max), S=64, D=32
    H, S, D = 64, 64, 32
    Q = torch.randn(H, D, device="cuda", generator=g)
    K8 = torch.randint(-128, 128, (H, S, D), device="cuda",
                       generator=g, dtype=torch.int8)
    V8 = torch.randint(-128, 128, (H, S, D), device="cuda",
                       generator=g, dtype=torch.int8)
    ks = torch.rand(H, S, device="cuda", generator=g) * 0.5 + 0.01
    vs = torch.rand(H, S, device="cuda", generator=g) * 0.5 + 0.01
    cases.append(_case(Q, K8, V8, ks, vs, H, S, D))
    # D=256 (max), H=8, S=128
    H, S, D = 8, 128, 256
    Q = torch.randn(H, D, device="cuda", generator=g)
    K8 = torch.randint(-128, 128, (H, S, D), device="cuda",
                       generator=g, dtype=torch.int8)
    V8 = torch.randint(-128, 128, (H, S, D), device="cuda",
                       generator=g, dtype=torch.int8)
    ks = torch.rand(H, S, device="cuda", generator=g) * 0.5 + 0.01
    vs = torch.rand(H, S, device="cuda", generator=g) * 0.5 + 0.01
    cases.append(_case(Q, K8, V8, ks, vs, H, S, D))
    # moderate: H=16, S=512, D=128
    H, S, D = 16, 512, 128
    Q = torch.randn(H, D, device="cuda", generator=g)
    K8 = torch.randint(-128, 128, (H, S, D), device="cuda",
                       generator=g, dtype=torch.int8)
    V8 = torch.randint(-128, 128, (H, S, D), device="cuda",
                       generator=g, dtype=torch.int8)
    ks = torch.rand(H, S, device="cuda", generator=g) * 0.5 + 0.01
    vs = torch.rand(H, S, device="cuda", generator=g) * 0.5 + 0.01
    cases.append(_case(Q, K8, V8, ks, vs, H, S, D))
    return cases


def check(args):
    Q, K8, V8, ks, vs, out, H, S, D = args
    want = _reference(Q, K8, V8, ks, vs, H, S, D)
    got = out.double()
    ok = torch.allclose(got, want, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(got).any()
    return bool(ok)
