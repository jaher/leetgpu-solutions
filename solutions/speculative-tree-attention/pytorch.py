# Speculative Tree Attention (LeetGPU #132, hard) — PyTorch.
# Node i attends to the P context tokens plus its root-to-node chain
# A(i); stable softmax over the union; fp64 chain, fp32 I/O.
import torch


def solve(Q, K_cache, V_cache, K_tree, V_tree, parents, output,
          T, P, H, D):
    Qd = Q.double().view(T, H, D)
    Kcd = K_cache.double().view(P, H, D)
    Vcd = V_cache.double().view(P, H, D)
    Ktd = K_tree.double().view(T, H, D)
    Vtd = V_tree.double().view(T, H, D)
    for i in range(T):
        chain = [i]
        p = int(parents[i])
        while p >= 0:
            chain.append(p)
            p = int(parents[p])
        for h in range(H):
            keys = torch.cat([Kcd[:, h], Ktd[chain, h]], dim=0)
            vals = torch.cat([Vcd[:, h], Vtd[chain, h]], dim=0)
            sc = keys @ Qd[i, h] / (D ** 0.5)
            w = torch.softmax(sc, dim=0)
            output.view(T, H, D)[i, h] = (w @ vals).float()
