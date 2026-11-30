# Multi-Scale Deformable Attention (LeetGPU #123, hard) — PyTorch.
# Per (q, h, l, p): map the normalized location to the level's grid
# (x = loc_x·W_l − 0.5), bilinear-interp the flat value rows with zero
# padding outside, weight by attn_weight as given. fp64 chain, fp32 I/O.
import torch


def solve(value, spatial_shapes, sampling_loc, attn_weight, output,
          num_queries, num_heads, head_dim, num_levels, num_points):
    Q, H, D, L, P = num_queries, num_heads, head_dim, num_levels, num_points
    vd = value.double()
    out = torch.zeros(Q, H, D, dtype=torch.float64, device=value.device)
    starts = [0]
    for l in range(L):
        starts.append(starts[-1] + int(spatial_shapes[l, 0]) *
                      int(spatial_shapes[l, 1]))
    for l in range(L):
        Hl, Wl = int(spatial_shapes[l, 0]), int(spatial_shapes[l, 1])
        x = sampling_loc[:, :, l, :, 0].double() * Wl - 0.5     # (Q, H, P)
        y = sampling_loc[:, :, l, :, 1].double() * Hl - 0.5
        x0 = x.floor()
        y0 = y.floor()
        dx = x - x0
        dy = y - y0
        for i in range(2):
            for j in range(2):
                r = (y0 + i).long()
                c = (x0 + j).long()
                wy = dy if i == 1 else (1 - dy)
                wx = dx if j == 1 else (1 - dx)
                ww = (wy * wx).unsqueeze(-1)                    # (Q, H, P, 1)
                valid = (r >= 0) & (r < Hl) & (c >= 0) & (c < Wl)
                r = r.clamp(0, Hl - 1)
                c = c.clamp(0, Wl - 1)
                idx = starts[l] + r * Wl + c                    # (Q, H, P)
                hidx = torch.arange(H, device=value.device)[None, :, None]
                pix = vd[idx, hidx]                             # (Q, H, P, D)
                contrib = ww * pix * valid.unsqueeze(-1)
                acc = (attn_weight[:, :, l, :].double().unsqueeze(-1) *
                       contrib).sum(dim=2)                      # (Q, H, D)
                out += acc
    output.copy_(out.float())
