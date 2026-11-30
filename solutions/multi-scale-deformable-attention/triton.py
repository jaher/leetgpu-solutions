# Multi-Scale Deformable Attention (LeetGPU #123, hard) — Triton.
# One program per (q, h): loops (l, p) pairs and the 4 bilinear
# corners, accumulating in fp64 over D lanes (D ≤ 64 → single 64-wide
# vector). Per corner: level lookup from spatial_shapes (host-side
# prefix sums passed as a small tensor), the (r, c) validity test with
# zero contribution outside, half-pixel weights.
import torch
import triton
import triton.language as tl


@triton.jit
def _msda_kernel(v_ptr, shapes_ptr, starts_ptr, loc_ptr, w_ptr, o_ptr,
                 D, L, P, H, BLOCK_D: tl.constexpr):
    q = tl.program_id(0)
    h = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    dm = offs_d < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float64)
    for l in range(0, L):
        Hl = tl.load(shapes_ptr + l * 2 + 0).to(tl.int64)
        Wl = tl.load(shapes_ptr + l * 2 + 1).to(tl.int64)
        st = tl.load(starts_ptr + l).to(tl.int64)
        for p in range(0, P):
            base = ((q * H + h) * L + l) * P + p
            lx = tl.load(loc_ptr + base * 2 + 0).to(tl.float64)
            ly = tl.load(loc_ptr + base * 2 + 1).to(tl.float64)
            aw = tl.load(w_ptr + base).to(tl.float64)
            x = lx * Wl.to(tl.float64) - 0.5
            y = ly * Hl.to(tl.float64) - 0.5
            x0f = tl.floor(x)
            y0f = tl.floor(y)
            dx = x - x0f
            dy = y - y0f
            for i in range(0, 2):
                for j in range(0, 2):
                    r = x0f * 0 + y0f + i     # int via float arithmetic
                    c = x0f + j
                    rin = (r >= 0) & (r < Hl.to(tl.float64))
                    cin = (c >= 0) & (c < Wl.to(tl.float64))
                    ok = rin & cin
                    wy = dy if i == 1 else (1.0 - dy)
                    wx = dx if j == 1 else (1.0 - dx)
                    ww = aw * wy * wx
                    # clamp for the load, zero the weight outside
                    rs = tl.minimum(tl.maximum(r, 0.0), Hl.to(tl.float64) - 1.0)
                    cs = tl.minimum(tl.maximum(c, 0.0), Wl.to(tl.float64) - 1.0)
                    vidx = (st + rs * Wl + cs).to(tl.int64)
                    pix = tl.load(v_ptr + vidx * (H * D) + h * D + offs_d,
                                  mask=dm & ok, other=0.0).to(tl.float64)
                    acc += ww * pix
    tl.store(o_ptr + (q * H + h) * D + offs_d, acc.to(tl.float32), mask=dm)


def solve(value, spatial_shapes, sampling_loc, attn_weight, output,
          num_queries, num_heads, head_dim, num_levels, num_points):
    Q, H, D, L, P = num_queries, num_heads, head_dim, num_levels, num_points
    dev = value.device
    starts = torch.zeros(L, dtype=torch.int32, device=dev)
    run = 0
    for l in range(L):
        starts[l] = run
        run += int(spatial_shapes[l, 0]) * int(spatial_shapes[l, 1])
    _msda_kernel[(Q, H)](value, spatial_shapes, starts, sampling_loc,
                         attn_weight, output, D, L, P, H, 64)
