# GAE Reverse Scan (LeetGPU #110) — Triton on the GB10 (sm_121).
# One program per batch row: the reverse recurrence
# carry = delta[t] + c*carry (t from S-1 down to 0, zero initial
# carry) is sequential per row, but rows are independent — B <= 256
# programs each sweeping S <= 65536 scalar steps with a scalar carry.
# delta computed on the fly (v[t+1] loaded per step, zero bootstrap at
# t = S-1). At B=64 rows the GPU stays busy and the perf shape
# (64x4096 = 262k sequential FMAs spread over 64 threads) is fast.
# A register-tile Hillis-Steele was rejected: tl.gather misbehaves on
# multi-warp lane sets here (S=128 gave 4e19 garbage), and the
# two-level chunk scan needs the same gather.
import torch
import triton
import triton.language as tl


@triton.jit
def _gae_kernel(r_ptr, v_ptr, a_ptr, S, gamma, c, BS: tl.constexpr):
    b = tl.program_id(0)
    carry = tl.zeros((), dtype=tl.float32)
    t = S - 1
    while t >= 0:
        rt = tl.load(r_ptr + b * S + t)
        vt = tl.load(v_ptr + b * S + t)
        # unconditional clamped load + mask (branch arms would need
        # exact dtype agreement — the adder-transformer #76 lesson)
        tnext = tl.minimum(t + 1, S - 1)
        nv = tl.load(v_ptr + b * S + tnext)
        nv = tl.where(t + 1 < S, nv, 0.0)
        delta = rt + gamma * nv - vt
        carry = delta + c * carry
        tl.store(a_ptr + b * S + t, carry)
        t -= 1


def solve(rewards: torch.Tensor, values: torch.Tensor,
          advantages: torch.Tensor, gamma: float, lam: float,
          B: int, S: int):
    # delta needs GAMMA on the next-value term; the carry uses
    # c = gamma*lam — pass both
    _gae_kernel[(B,)](rewards, values, advantages, S, gamma, gamma * lam,
                      BS=1, num_warps=1)
