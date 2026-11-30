import torch, triton, triton.language as tl

@triton.jit
def _k2(x_ptr, k_ptr, o_ptr, in_d, in_r, in_c, kd, kr, kc,
        out_d, out_r, out_c, BLOCK_C: tl.constexpr, KMAX: tl.constexpr):
    pz = tl.program_id(0)
    py = tl.program_id(1)
    pc = tl.program_id(2)
    oz = pz
    orow = py
    ocol = pc * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = ocol < out_c
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    kk = tl.arange(0, KMAX)
    kmask1d = kk < kc
    for dz in range(0, kd):
        for dy in range(0, kr):
            kvec = tl.load(k_ptr + (dz * kr + dy) * kc + kk, mask=kmask1d, other=0.0)
            in_base = ((oz + dz) * in_r + (orow + dy)) * in_c + ocol
            # window (BLOCK_C, KMAX): in[oz+dz, orow+dy, ocol+dx]
            win = in_base[:, None] + kk[None, :]
            wmask = cmask[:, None] & kmask1d[None, :]
            w = tl.load(x_ptr + win, mask=wmask, other=0.0)
            acc += tl.sum(w * kvec[None, :], axis=1)
    tl.store(o_ptr + (oz * out_r + orow) * out_c + ocol, acc, mask=cmask)

def solve(inp, k, out, id, ir, ic, kd, kr, kc):
    OD, OR, OC = id - kd + 1, ir - kr + 1, ic - kc + 1
    KMAX = triton.next_power_of_2(kc)
    grid = (OD, OR, (OC + 127) // 128)
    _k2[grid](inp, k, out, id, ir, ic, kd, kr, kc, OD, OR, OC,
              BLOCK_C=128, KMAX=KMAX, num_warps=4)
