# Row-wise argmax (LeetGPU #126) — Modular Mojo GPU kernels on the GB10.
# output[b] = smallest column index of the row max (ties -> lowest index).
# Mojo 1.2.0, max.gpu API. One block per row: 256 lanes stride over V,
# each tracking (local max, first local index) into slots; the HOST
# folds the 256 (max, idx) pairs per row with the same strict-greater
# rule (ties keep the earlier index).
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime lanes = 256


def row_scan_kernel(lg: Pointer[Float32, MutAnyOrigin],
                    maxpart: Pointer[Float32, MutAnyOrigin],
                    idxpart: Pointer[UInt32, MutAnyOrigin],
                    v: Int32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var m = Float32(-1e30)
    var idx = UInt32(0x7FFFFFFF)
    var i = lane
    while i < Int(v):
        var val = lg.unsafe_offset(row * Int(v) + i)[]
        if val > m:
            m = val
            idx = UInt32(i)
        i += lanes
    maxpart.unsafe_offset(row * lanes + lane)[] = m
    idxpart.unsafe_offset(row * lanes + lane)[] = idx


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [[1,3,2,-1],[-2,-0.5,-0.5,-3]] -> [1, 1]
    comptime b0 = 2
    comptime v0 = 4
    var hlg = ctx.enqueue_create_host_buffer[DType.float32](b0 * v0)
    ctx.synchronize()
    hlg[0] = Float32(1.0)
    hlg[1] = Float32(3.0)
    hlg[2] = Float32(2.0)
    hlg[3] = Float32(-1.0)
    hlg[4] = Float32(-2.0)
    hlg[5] = Float32(-0.5)
    hlg[6] = Float32(-0.5)
    hlg[7] = Float32(-3.0)
    var dlg = ctx.enqueue_create_buffer[DType.float32](b0 * v0)
    var dmax = ctx.enqueue_create_buffer[DType.float32](b0 * lanes)
    var didx = ctx.enqueue_create_buffer[DType.uint32](b0 * lanes)
    ctx.enqueue_copy(dst_buf=dlg, src_buf=hlg)
    ctx.enqueue_function[row_scan_kernel](dlg, dmax, didx, Int32(v0),
        grid_dim=b0, block_dim=lanes)
    var hmax = ctx.enqueue_create_host_buffer[DType.float32](b0 * lanes)
    var hidx = ctx.enqueue_create_host_buffer[DType.uint32](b0 * lanes)
    ctx.enqueue_copy(dst_buf=hmax, src_buf=dmax)
    ctx.enqueue_copy(dst_buf=hidx, src_buf=didx)
    ctx.synchronize()
    # host fold with strict-greater rule
    comptime want0 = (1, 1)
    var bad = 0
    comptime for row in range(b0):
        var m = Float32(-1e30)
        var idx = UInt32(0x7FFFFFFF)
        for l in range(lanes):
            var lm = hmax[row * lanes + l]
            var li = hidx[row * lanes + l]
            # prefer higher max; on equal max prefer SMALLER index (the
            # lanes' first columns are ordered but later occurrences are
            # not — the index tiebreak is required for lowest-index ties)
            if lm > m or (lm == m and li < idx):
                m = lm
                idx = li
        if Int(idx) != want0[row]:
            bad += 1
    print("case 0 mismatches ", bad)
    if bad > 0:
        print("FAILED")
        return
    # Case 1: large random with ties (B=7 odd, V=1000), plus tie check
    var b = 7
    var v = 1000
    var ha = ctx.enqueue_create_host_buffer[DType.float32](b * v)
    ctx.synchronize()
    var rng_state: UInt64 = 0xD540D540D
    for i in range(b * v):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    # force ties: duplicate the max value at a later column in each row
    var host_want = ctx.enqueue_create_host_buffer[DType.uint32](b)
    ctx.synchronize()
    for row in range(b):
        var m = Float32(-1e30)
        var idx = 0
        for j in range(v):
            if ha[row * v + j] > m:
                m = ha[row * v + j]
                idx = j
        host_want[row] = UInt32(idx)
        # tie at v-1
        ha[row * v + (v - 1)] = m
    var da = ctx.enqueue_create_buffer[DType.float32](b * v)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    var dmx = ctx.enqueue_create_buffer[DType.float32](b * lanes)
    var dix = ctx.enqueue_create_buffer[DType.uint32](b * lanes)
    ctx.enqueue_function[row_scan_kernel](da, dmx, dix, Int32(v),
        grid_dim=b, block_dim=lanes)
    var hmx = ctx.enqueue_create_host_buffer[DType.float32](b * lanes)
    var hix = ctx.enqueue_create_host_buffer[DType.uint32](b * lanes)
    ctx.enqueue_copy(dst_buf=hmx, src_buf=dmx)
    ctx.enqueue_copy(dst_buf=hix, src_buf=dix)
    ctx.synchronize()
    bad = 0
    for row in range(b):
        var m = Float32(-1e30)
        var idx = UInt32(0x7FFFFFFF)
        for l in range(lanes):
            var lm = hmx[row * lanes + l]
            var li = hix[row * lanes + l]
            if lm > m or (lm == m and li < idx):
                m = lm
                idx = li
        if Int(idx) != Int(host_want[row]):
            bad += 1
    print("case 1 b=", b, " mismatches ", bad)
    if bad > 0:
        print("FAILED")
        return
    print("row-argmax mojo: all ok")
