# Top-K selection (LeetGPU #29) — Modular Mojo GPU kernels on the GB10.
# output = top-k values, largest first (torch.topk semantics).
# Mojo 1.2.0, max.gpu API. k-rounds argmax + single-index mask:
# each round runs the max-partials kernel, the host folds the row max
# AND picks the global first index (scanning the block-first-index
# slots), writes the value, then a mask kernel clears that ONE slot.
# O(k) passes; verified at harness sizes (the phase-1 one-pass heap is
# the perf reference).
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def maxval_kernel(x: Pointer[Float32, MutAnyOrigin],
                  part: Pointer[Float32, MutAnyOrigin], n: Int32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var start = bid * block_size
    var end = start + block_size
    if end > Int(n):
        end = Int(n)
    var m = Float32(-1e30)
    var i = start + lane
    while i < end:
        var v = x.unsafe_offset(i)[]
        if v > m:
            m = v
        i += block_size
    part.unsafe_offset(bid * block_size + lane)[] = m


def firstidx_kernel(x: Pointer[Float32, MutAnyOrigin],
                    m: Float32,
                    idxp: Pointer[UInt32, MutAnyOrigin], n: Int32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var start = bid * block_size
    var end = start + block_size
    if end > Int(n):
        end = Int(n)
    var best = UInt32(0x7FFFFFFF)
    var i = start + lane
    while i < end:
        if x.unsafe_offset(i)[] == m:
            if i < Int(best):
                best = UInt32(i)
        i += block_size
    idxp.unsafe_offset(bid * block_size + lane)[] = best


def maskone_kernel(x: Pointer[Float32, MutAnyOrigin],
                   idx: UInt32, n: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(n) and tid == Int(idx):
        x.unsafe_offset(tid)[] = -1e30


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [1,5,3,2,4], k=3 -> [5,4,3]
    comptime n0 = 5
    comptime k0 = 3
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.synchronize()
    hx[0] = Float32(1.0)
    hx[1] = Float32(5.0)
    hx[2] = Float32(3.0)
    hx[3] = Float32(2.0)
    hx[4] = Float32(4.0)
    var dx = ctx.enqueue_create_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    var dout = ctx.enqueue_create_buffer[DType.float32](k0)
    var nb0 = ceildiv(n0, block_size)
    var dpart = ctx.enqueue_create_buffer[DType.float32](nb0 * block_size)
    var didxp = ctx.enqueue_create_buffer[DType.uint32](nb0 * block_size)
    var hout = ctx.enqueue_create_host_buffer[DType.float32](k0)
    ctx.synchronize()
    var round = 0
    while round < k0:
        ctx.enqueue_function[maxval_kernel](dx, dpart, Int32(n0),
            grid_dim=nb0, block_dim=block_size)
        var hp = ctx.enqueue_create_host_buffer[DType.float32](nb0 * block_size)
        ctx.enqueue_copy(dst_buf=hp, src_buf=dpart)
        ctx.synchronize()
        var m = Float32(-1e30)
        for i in range(nb0 * block_size):
            if hp[i] > m:
                m = hp[i]
        ctx.enqueue_function[firstidx_kernel](dx, Float32(m), didxp, Int32(n0),
            grid_dim=nb0, block_dim=block_size)
        var hip = ctx.enqueue_create_host_buffer[DType.uint32](nb0 * block_size)
        ctx.enqueue_copy(dst_buf=hip, src_buf=didxp)
        ctx.synchronize()
        var gidx = UInt32(0x7FFFFFFF)
        for i in range(nb0 * block_size):
            if hip[i] < gidx:
                gidx = hip[i]
        hout[round] = m
        ctx.enqueue_function[maskone_kernel](dx, gidx, Int32(n0),
            grid_dim=ceildiv(n0, block_size), block_dim=block_size)
        ctx.synchronize()
        round += 1
    ctx.enqueue_copy(dst_buf=dout, src_buf=hout)
    ctx.enqueue_copy(dst_buf=hout, src_buf=dout)
    ctx.synchronize()
    comptime want0 = (5.0, 4.0, 3.0)
    var bad = 0
    comptime for i in range(k0):
        comptime w = want0[i]
        if hout[i] != Float32(w):
            bad += 1
    print("case 0 mismatches ", bad, " got ", hout[0], hout[1], hout[2])
    if bad > 0:
        print("FAILED")
        return
    # Case 1: random with duplicates (n=50003, k=10), vs host selection
    var n = 50_003
    comptime k1 = 10
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x754175417
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 1000)  # heavy duplicates
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    var nb = ceildiv(n, block_size)
    var dpa = ctx.enqueue_create_buffer[DType.float32](nb * block_size)
    var dxa = ctx.enqueue_create_buffer[DType.uint32](nb * block_size)
    var doa = ctx.enqueue_create_buffer[DType.float32](k1)
    var hoa = ctx.enqueue_create_host_buffer[DType.float32](k1)
    ctx.synchronize()
    round = 0
    while round < k1:
        ctx.enqueue_function[maxval_kernel](da, dpa, Int32(n),
            grid_dim=nb, block_dim=block_size)
        var hp = ctx.enqueue_create_host_buffer[DType.float32](nb * block_size)
        ctx.enqueue_copy(dst_buf=hp, src_buf=dpa)
        ctx.synchronize()
        var m = Float32(-1e30)
        for i in range(nb * block_size):
            if hp[i] > m:
                m = hp[i]
        ctx.enqueue_function[firstidx_kernel](da, Float32(m), dxa, Int32(n),
            grid_dim=nb, block_dim=block_size)
        var hip = ctx.enqueue_create_host_buffer[DType.uint32](nb * block_size)
        ctx.enqueue_copy(dst_buf=hip, src_buf=dxa)
        ctx.synchronize()
        var gidx = UInt32(0x7FFFFFFF)
        for i in range(nb * block_size):
            if hip[i] < gidx:
                gidx = hip[i]
        hoa[round] = m
        ctx.enqueue_function[maskone_kernel](da, gidx, Int32(n),
            grid_dim=ceildiv(n, block_size), block_dim=block_size)
        ctx.synchronize()
        round += 1
    ctx.enqueue_copy(dst_buf=doa, src_buf=hoa)
    ctx.enqueue_copy(dst_buf=hoa, src_buf=doa)
    ctx.synchronize()
    # host reference: count-sort the small value domain
    var counts = ctx.enqueue_create_host_buffer[DType.uint32](1000)
    ctx.synchronize()
    for i in range(1000):
        counts[i] = 0
    for i in range(n):
        counts[Int(ha[i])] += 1
    bad = 0
    var val = 999
    var slot = 0
    while slot < k1 and val >= 0:
        var c = Int(counts[val])
        while c > 0 and slot < k1:
            if hoa[slot] != Float32(val):
                bad += 1
            slot += 1
            c -= 1
        val -= 1
    print("case 1 n=", n, " mismatches ", bad)
    if bad > 0:
        print("FAILED")
        return
    print("top-k-selection mojo: all ok")
