# Dot product (LeetGPU #17) — Modular Mojo GPU kernels on the GB10.
# result[0] = A . B. Mojo 1.2.0, max.gpu API. Two-kernel partials scheme
# (no float atomics in the 1.2 pointer API — reduction round):
#   k1: per-block mul+sum into per-lane slots (256 lanes / block);
#   k2: one block, lane L sums its column across blocks; HOST folds 256.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def mulsum_kernel(a: Pointer[Float32, MutAnyOrigin],
                  b: Pointer[Float32, MutAnyOrigin],
                  part: Pointer[Float32, MutAnyOrigin], n: Int32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var start = bid * block_size
    var end = start + block_size
    if end > Int(n):
        end = Int(n)
    var acc: Float32 = Float32(0.0)
    var i = start + lane
    while i < end:
        acc += a.unsafe_offset(i)[] * b.unsafe_offset(i)[]
        i += block_size
    part.unsafe_offset(bid * block_size + lane)[] = acc


def colsum_kernel(part: Pointer[Float32, MutAnyOrigin],
                  dst: Pointer[Float32, MutAnyOrigin], n_blocks: Int32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if bid == 0 and lane < block_size:
        var acc: Float32 = Float32(0.0)
        var b = 0
        while b < Int(n_blocks):
            acc += part.unsafe_offset(b * block_size + lane)[]
            b += 1
        dst.unsafe_offset(lane)[] = acc


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [1,2,3,4]·[5,6,7,8] = 70
    comptime n0 = 4
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n0)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.synchronize()
    ha[0] = Float32(1.0)
    ha[1] = Float32(2.0)
    ha[2] = Float32(3.0)
    ha[3] = Float32(4.0)
    hb[0] = Float32(5.0)
    hb[1] = Float32(6.0)
    hb[2] = Float32(7.0)
    hb[3] = Float32(8.0)
    var nb0 = ceildiv(n0, block_size)
    var da = ctx.enqueue_create_buffer[DType.float32](n0)
    var db = ctx.enqueue_create_buffer[DType.float32](n0)
    var dp = ctx.enqueue_create_buffer[DType.float32](nb0 * block_size)
    var dr = ctx.enqueue_create_buffer[DType.float32](block_size)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.enqueue_function[mulsum_kernel](da, db, dp, Int32(n0),
        grid_dim=nb0, block_dim=block_size)
    ctx.enqueue_function[colsum_kernel](dp, dr, Int32(nb0),
        grid_dim=1, block_dim=block_size)
    var hr = ctx.enqueue_create_host_buffer[DType.float32](block_size)
    ctx.enqueue_copy(dst_buf=hr, src_buf=dr)
    ctx.synchronize()
    var total: Float64 = 0.0
    for i in range(block_size):
        total += Float64(hr[i])
    var err = abs(Float32(total) - Float32(70.0))
    print("case 0 dot ", total, " (want 70) err ", err)
    if err > 1e-4:
        print("FAILED")
        return
    # Case 1: large random (odd), [-1, 1]
    var n = 1_000_003
    var ha1 = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hb1 = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x854085408
    var host_dot: Float64 = 0.0
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha1[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hb1[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        host_dot += Float64(ha1[i]) * Float64(hb1[i])
    var nb = ceildiv(n, block_size)
    var da1 = ctx.enqueue_create_buffer[DType.float32](n)
    var db1 = ctx.enqueue_create_buffer[DType.float32](n)
    var dp1 = ctx.enqueue_create_buffer[DType.float32](nb * block_size)
    var dr1 = ctx.enqueue_create_buffer[DType.float32](block_size)
    ctx.enqueue_copy(dst_buf=da1, src_buf=ha1)
    ctx.enqueue_copy(dst_buf=db1, src_buf=hb1)
    ctx.enqueue_function[mulsum_kernel](da1, db1, dp1, Int32(n),
        grid_dim=nb, block_dim=block_size)
    ctx.enqueue_function[colsum_kernel](dp1, dr1, Int32(nb),
        grid_dim=1, block_dim=block_size)
    var hr1 = ctx.enqueue_create_host_buffer[DType.float32](block_size)
    ctx.enqueue_copy(dst_buf=hr1, src_buf=dr1)
    ctx.synchronize()
    total = 0.0
    for i in range(block_size):
        total += Float64(hr1[i])
    var rel = abs(Float32(total) - Float32(host_dot)) / Float32(abs(host_dot) + 1.0)
    print("case 1 n=", n, " dot ", total, " host ", host_dot, " rel-err ", rel)
    if rel > 1e-4:
        print("FAILED")
        return
    print("dot-product mojo: all ok")
