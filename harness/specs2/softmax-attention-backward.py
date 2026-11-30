# Phase-2 spec: softmax-attention-backward (LeetGPU #111, medium).
# Backward of O = softmax(QK^T/sqrt(d)) V: P = softmax(QK^T/sqrt(d));
# dV = P^T dO; dP = dO V^T; dS = (dP - rowsum(dP*P))*P / sqrt(d);
# dQ = dS K; dK = dS^T Q. fp32, fp64 ref (mirrors CUDA harness), tol
# atol=rtol=1e-4. Cases mirror the CUDA spec (incl. handmade).
import torch


def _reference(Q, K, V, dO, M, N, d):
    scale = d ** 0.5
    S = (Q.double() @ K.double().t()) / scale
    P = torch.softmax(S, dim=-1)
    dV = P.t() @ dO.double()
    dP = dO.double() @ V.double().t()
    dS = (dP - (dP * P).sum(-1, keepdim=True)) * P / scale
    dQ = dS @ K.double()
    dK = dS.t() @ Q.double()
    return dQ, dK, dV


def cases():
    cases = []
    handmade = [
        (1, 1, 1, [1.0], [1.0], [2.0], [1.0]),
        (2, 3, 4, [1, 0, 0, 0, 0, 1, 0, 0],
         [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
         [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
         [1, 0, 0, 0, 0, 1, 0, 0]),
    ]
    for M, N, d, q, k, v, do in handmade:
        Q = torch.tensor(q, device="cuda").reshape(M, d).float()
        K = torch.tensor(k, device="cuda").reshape(N, d).float()
        V = torch.tensor(v, device="cuda").reshape(N, d).float()
        dO = torch.tensor(do, device="cuda").reshape(M, d).float()
        dQ = torch.full((M, d), 777.0, device="cuda")
        dK = torch.full((N, d), 777.0, device="cuda")
        dV = torch.full((N, d), 777.0, device="cuda")
        cases.append((Q, K, V, dO, dQ, dK, dV, M, N, d))
    g = torch.Generator(device="cuda").manual_seed(111)
    specs = [(3, 2, 4), (4, 4, 3), (16, 16, 8), (64, 128, 32),
             (30, 15, 7), (100, 255, 50), (256, 256, 64)]
    for M, N, d in specs:
        Q = torch.empty(M, d, device="cuda").normal_(0, 1, generator=g)
        K = torch.empty(N, d, device="cuda").normal_(0, 1, generator=g)
        V = torch.empty(N, d, device="cuda").normal_(0, 1, generator=g)
        dO = torch.empty(M, d, device="cuda").normal_(0, 1, generator=g)
        dQ = torch.full((M, d), 777.0, device="cuda")
        dK = torch.full((N, d), 777.0, device="cuda")
        dV = torch.full((N, d), 777.0, device="cuda")
        cases.append((Q, K, V, dO, dQ, dK, dV, M, N, d))
    return cases


def check(args):
    Q, K, V, dO, dQ, dK, dV, M, N, d = args
    rq, rk, rv = _reference(Q, K, V, dO, M, N, d)
    return (torch.allclose(dQ, rq.float(), atol=1e-4, rtol=1e-4) and
            torch.allclose(dK, rk.float(), atol=1e-4, rtol=1e-4) and
            torch.allclose(dV, rv.float(), atol=1e-4, rtol=1e-4))
