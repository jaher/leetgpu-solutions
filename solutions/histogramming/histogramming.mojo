# Histogramming (LeetGPU #13) — Modular Mojo GPU kernels on the GB10.
# Count int32 values in [0, num_bins) into bins (skip out-of-range).
# Mojo 1.2.0, max.gpu API. No atomics in this driver path: kernel 1 =
# one block per 256-element chunk, lane 0 serially bumps the block's
# PRIVATE 256-bin row (part[b*256 + value]); kernel 2 sums rows
# column-wise (one block per bin). All rows are private — no races.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime chunk = 256


def hist_kernel(x: Pointer[UInt32, MutAnyOrigin],
                part: Pointer[UInt32, MutAnyOrigin],
                n: Int32, num_bins: Int32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if lane == 0:
        var start = bid * chunk
        var end = start + chunk
        if end > Int(n):
            end = Int(n)
        var base = bid * 256
        var i = start
        while i < end:
            var v = x.unsafe_offset(i)[]
            if v < UInt32(num_bins):  # UInt32 is never negative
                part.unsafe_offset(base + Int(v))[] += 1
            i += 1


def colsum_kernel(part: Pointer[UInt32, MutAnyOrigin],
                  h: Pointer[UInt32, MutAnyOrigin],
                  n_blocks: Int32, num_bins: Int32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if bid < Int(num_bins) and lane == 0:
        var acc: UInt32 = 0
        var b = 0
        while b < Int(n_blocks):
            acc += part.unsafe_offset(b * 256 + bid)[]
            b += 1
        h.unsafe_offset(bid)[] = acc


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [0,1,2,1,0], 3 bins -> [2,2,1]
    comptime n0 = 5
    var hx = ctx.enqueue_create_host_buffer[DType.uint32](n0)
    ctx.synchronize()
    hx[0] = UInt32(0)
    hx[1] = UInt32(1)
    hx[2] = UInt32(2)
    hx[3] = UInt32(1)
    hx[4] = UInt32(0)
    comptime nb0 = 3
    var nb0blocks = ceildiv(n0, chunk)
    var dx = ctx.enqueue_create_buffer[DType.uint32](n0)
    var dpart = ctx.enqueue_create_buffer[DType.uint32](nb0blocks * 256)
    var dh = ctx.enqueue_create_buffer[DType.uint32](nb0)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[hist_kernel](dx, dpart, Int32(n0), Int32(nb0),
        grid_dim=nb0blocks, block_dim=chunk)
    ctx.enqueue_function[colsum_kernel](dpart, dh, Int32(nb0blocks), Int32(nb0),
        grid_dim=nb0, block_dim=1)
    var hh = ctx.enqueue_create_host_buffer[DType.uint32](nb0)
    ctx.enqueue_copy(dst_buf=hh, src_buf=dh)
    ctx.synchronize()
    comptime want0 = (2, 2, 1)
    var bad = 0
    comptime for i in range(nb0):
        if hh[i] != UInt32(want0[i]):
            bad += 1
    print("case 0 mismatches ", bad)
    if bad > 0:
        print("FAILED")
        return
    # Case 1: large random (odd), 64 bins, values [0, 64) + out-of-range sprinkles
    var n = 1_000_003
    var nb = 64
    var ha = ctx.enqueue_create_host_buffer[DType.uint32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0xC540C540C
    var host_hist = ctx.enqueue_create_host_buffer[DType.uint32](nb)
    ctx.synchronize()
    for b in range(nb):
        host_hist[b] = 0
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        var v = UInt32((rng_state >> 33) % UInt64(nb + 8))  # includes out-of-range
        ha[i] = v
        if v < UInt32(nb):
            host_hist[Int(v)] += 1
    var nblocks = ceildiv(n, chunk)
    var da = ctx.enqueue_create_buffer[DType.uint32](n)
    var dpart1 = ctx.enqueue_create_buffer[DType.uint32](nblocks * 256)
    var dh1 = ctx.enqueue_create_buffer[DType.uint32](nb)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[hist_kernel](da, dpart1, Int32(n), Int32(nb),
        grid_dim=nblocks, block_dim=chunk)
    ctx.enqueue_function[colsum_kernel](dpart1, dh1, Int32(nblocks), Int32(nb),
        grid_dim=nb, block_dim=1)
    var hh1 = ctx.enqueue_create_host_buffer[DType.uint32](nb)
    ctx.enqueue_copy(dst_buf=hh1, src_buf=dh1)
    ctx.synchronize()
    bad = 0
    for b in range(nb):
        if hh1[b] != host_hist[b]:
            bad += 1
    print("case 1 n=", n, " mismatches ", bad)
    if bad > 0:
        print("FAILED")
        return
    print("histogramming mojo: all ok")
