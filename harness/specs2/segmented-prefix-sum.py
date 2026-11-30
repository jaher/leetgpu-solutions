# Phase-2 spec: segmented-prefix-sum (LeetGPU #70).
# out[i] = exclusive prefix sum within i's segment (flags[i]=1 starts a
# segment; flags[0] always 1 in the data). Reference fp64 run reset at
# each flag (mirrors the harness). tol 1e-3 (compare_f). Perf N=50M,
# segments of 256.
import torch


def _make(n, seg_len, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    v = torch.empty(n, device="cuda")
    # match the harness LCG values
    hv = torch.empty(n, dtype=torch.float64, device="cuda")
    s = seed
    # generate on CPU in chunks to match the LCG exactly
    import numpy as np
    arr = np.empty(n, dtype=np.float32)
    state = np.uint64(seed)
    mult = np.uint64(1664525)
    inc = np.uint64(1013904223)
    for i in range(n):
        state = state * mult + inc
        arr[i] = -1.0 + 2.0 * np.float32((int(state) >> 8) & 0xFFFF) / 65536.0
    v = torch.from_numpy(arr).to("cuda")
    flags = torch.zeros(n, dtype=torch.int32, device="cuda")
    flags[::seg_len] = 1
    flags[0] = 1
    return v, flags


def cases():
    cases = []
    for n, seg_len, seed in [(1, 1, 1), (4, 2, 2), (16, 4, 3), (1000, 7, 4),
                             (1000, 256, 5), (1_000_000, 256, 6)]:
        v, f = _make(n, seg_len, seed)
        o = torch.full((n,), 777.0, device="cuda")
        cases.append((v, f, o, n))
    return cases


def check(args):
    v, f, o, n = args
    fd = f.double()
    # segment ids: cumsum of flags - 1
    seg = torch.cumsum(fd, 0).long() - 1
    # exclusive prefix within segment: global exclusive cumsum minus
    # each segment's start offset
    gc = torch.cumsum(v.double(), 0) - v.double()  # exclusive global
    # segment starts: the flag positions, in order (flags[0]=1 in the data)
    start_pos = torch.nonzero(f == 1, as_tuple=False).view(-1)
    starts = gc[start_pos]
    ref = gc - starts[seg]
    return torch.allclose(o, ref.float(), atol=1e-3, rtol=1e-3)
