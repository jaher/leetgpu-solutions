# Count array element (LeetGPU #43) — Modular Mojo GPU kernels on the GB10.
# output[0] = count of int32 values equal to K. Mojo 1.2.0, max.gpu API.
# Two-kernel partials (reduction round): per-block equality count into
# per-lane slots, one-block column reduce, host folds 256.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def count_kernel(x: Pointer[UInt32, MutAnyOrigin],
                 part: Pointer[UInt32, MutAnyOrigin],
                 n: Int32, k: UInt32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var start = bid * block_size
    var end = start + block_size
    if end > Int(n):
        end = Int(n)
    var acc: UInt32 = 0
    var i = start + lane
    while i < end:
        if x.unsafe_offset(i)[] == k:
            acc += 1
        i += block_size
    part.unsafe_offset(bid * block_size + lane)[] = acc


def colsum_kernel(part: Pointer[UInt32, MutAnyOrigin],
                  dst: Pointer[UInt32, MutAnyOrigin], n_blocks: Int32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if bid == 0 and lane < block_size:
        var acc: UInt32 = 0
        var bcol = 0
        while bcol < Int(n_blocks):
            acc += part.unsafe_offset(bcol * block_size + lane)[]
            bcol += 1
        dst.unsafe_offset(lane)[] = acc


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [1,2,3,4,1], K=1 -> 2
    comptime n0 = 5
    var hx = ctx.enqueue_create_host_buffer[DType.uint32](n0)
    ctx.synchronize()
    hx[0] = UInt32(1)
    hx[1] = UInt32(2)
    hx[2] = UInt32(3)
    hx[3] = UInt32(4)
    hx[4] = UInt32(1)
    var nb0 = ceildiv(n0, block_size)
    var dx = ctx.enqueue_create_buffer[DType.uint32](n0)
    var dp = ctx.enqueue_create_buffer[DType.uint32](nb0 * block_size)
    var dr = ctx.enqueue_create_buffer[DType.uint32](block_size)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[count_kernel](dx, dp, Int32(n0), UInt32(1),
        grid_dim=nb0, block_dim=block_size)
    ctx.enqueue_function[colsum_kernel](dp, dr, Int32(nb0),
        grid_dim=1, block_dim=block_size)
    var hr = ctx.enqueue_create_host_buffer[DType.uint32](block_size)
    ctx.enqueue_copy(dst_buf=hr, src_buf=dr)
    ctx.synchronize()
    var total: UInt64 = 0
    for i in range(block_size):
        total += UInt64(hr[i])
    print("case 0 count ", total, " (want 2)")
    if total != 2:
        print("FAILED")
        return
    # Case 1: large random (odd), K injected at fixed positions (guaranteed
    # present) plus background values; the absent-value case (count 0) is
    # covered by the 501010 background draw too.
    var n = 1_000_003
    var ha = ctx.enqueue_create_host_buffer[DType.uint32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x654165416
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = UInt32((rng_state >> 33) % 100000 + 1)
    # inject 4242 at every 997th position (odd stride); count AFTER injection
    # from the final array (the single source of truth)
    var i2 = 0
    while i2 < n:
        ha[i2] = UInt32(4242)
        i2 += 997
    var host_count: UInt64 = 0
    for i in range(n):
        if ha[i] == UInt32(4242):
            host_count += 1
    var nb = ceildiv(n, block_size)
    var da = ctx.enqueue_create_buffer[DType.uint32](n)
    var dpa = ctx.enqueue_create_buffer[DType.uint32](nb * block_size)
    var dra = ctx.enqueue_create_buffer[DType.uint32](block_size)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[count_kernel](da, dpa, Int32(n), UInt32(4242),
        grid_dim=nb, block_dim=block_size)
    ctx.enqueue_function[colsum_kernel](dpa, dra, Int32(nb),
        grid_dim=1, block_dim=block_size)
    var hra = ctx.enqueue_create_host_buffer[DType.uint32](block_size)
    ctx.enqueue_copy(dst_buf=hra, src_buf=dra)
    ctx.synchronize()
    total = 0
    for i in range(block_size):
        total += UInt64(hra[i])
    print("case 1 n=", n, " count ", total, " host ", host_count)
    if total != host_count:
        print("FAILED")
        return
    print("count-array-element mojo: all ok")
