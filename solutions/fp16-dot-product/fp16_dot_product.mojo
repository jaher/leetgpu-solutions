# FP16 dot product (LeetGPU #58) — Modular Mojo GPU kernels on the GB10.
# result[0] = A . B, fp16 in/out with fp32 accumulate. Mojo 1.2.0,
# max.gpu API. Two-kernel partials scheme (reduction round): per-block
# fp16 mul with fp32 accumulation into per-lane slots, one-block column
# reduce, host folds 256 + rounds to fp16.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def mulsum_kernel(a: Pointer[Float16, MutAnyOrigin],
                  b: Pointer[Float16, MutAnyOrigin],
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
        acc += Float32(a.unsafe_offset(i)[]) * Float32(b.unsafe_offset(i)[])
        i += block_size
    part.unsafe_offset(bid * block_size + lane)[] = acc


def colsum_kernel(part: Pointer[Float32, MutAnyOrigin],
                  dst: Pointer[Float16, MutAnyOrigin], n_blocks: Int32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if bid == 0 and lane < block_size:
        var acc: Float32 = Float32(0.0)
        var bcol = 0
        while bcol < Int(n_blocks):
            acc += part.unsafe_offset(bcol * block_size + lane)[]
            bcol += 1
        dst.unsafe_offset(lane)[] = Float16(acc)


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [1,2,3,4]·[5,6,7,8] = 70
    comptime n0 = 4
    var ha = ctx.enqueue_create_host_buffer[DType.float16](n0)
    var hb = ctx.enqueue_create_host_buffer[DType.float16](n0)
    ctx.synchronize()
    ha[0] = Float16(1.0)
    ha[1] = Float16(2.0)
    ha[2] = Float16(3.0)
    ha[3] = Float16(4.0)
    hb[0] = Float16(5.0)
    hb[1] = Float16(6.0)
    hb[2] = Float16(7.0)
    hb[3] = Float16(8.0)
    var nb0 = ceildiv(n0, block_size)
    var da = ctx.enqueue_create_buffer[DType.float16](n0)
    var db = ctx.enqueue_create_buffer[DType.float16](n0)
    var dp = ctx.enqueue_create_buffer[DType.float32](nb0 * block_size)
    var dr = ctx.enqueue_create_buffer[DType.float16](block_size)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.enqueue_function[mulsum_kernel](da, db, dp, Int32(n0),
        grid_dim=nb0, block_dim=block_size)
    ctx.enqueue_function[colsum_kernel](dp, dr, Int32(nb0),
        grid_dim=1, block_dim=block_size)
    var hr = ctx.enqueue_create_host_buffer[DType.float16](block_size)
    ctx.enqueue_copy(dst_buf=hr, src_buf=dr)
    ctx.synchronize()
    var total: Float64 = 0.0
    for i in range(block_size):
        total += Float64(hr[i])
    var err = abs(Float32(total) - Float32(70.0))
    print("case 0 dot ", total, " (want 70) err ", err)
    if err > 0.05:
        print("FAILED")
        return
    # Case 1: large random (odd), [-1, 1]
    var n = 1_000_003
    var ha1 = ctx.enqueue_create_host_buffer[DType.float16](n)
    var hb1 = ctx.enqueue_create_host_buffer[DType.float16](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x454145414
    var host_dot: Float64 = 0.0
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha1[i] = Float16(Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0)
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hb1[i] = Float16(Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0)
        host_dot += Float64(ha1[i]) * Float64(hb1[i])
    var nb = ceildiv(n, block_size)
    var da1 = ctx.enqueue_create_buffer[DType.float16](n)
    var db1 = ctx.enqueue_create_buffer[DType.float16](n)
    var dp1 = ctx.enqueue_create_buffer[DType.float32](nb * block_size)
    var dr1 = ctx.enqueue_create_buffer[DType.float16](block_size)
    ctx.enqueue_copy(dst_buf=da1, src_buf=ha1)
    ctx.enqueue_copy(dst_buf=db1, src_buf=hb1)
    ctx.enqueue_function[mulsum_kernel](da1, db1, dp1, Int32(n),
        grid_dim=nb, block_dim=block_size)
    ctx.enqueue_function[colsum_kernel](dp1, dr1, Int32(nb),
        grid_dim=1, block_dim=block_size)
    var hr1 = ctx.enqueue_create_host_buffer[DType.float16](block_size)
    ctx.enqueue_copy(dst_buf=hr1, src_buf=dr1)
    ctx.synchronize()
    total = 0.0
    for i in range(block_size):
        total += Float64(hr1[i])
    var rel = abs(Float32(total) - Float32(host_dot)) / Float32(abs(host_dot) + 1.0)
    print("case 1 n=", n, " dot ", total, " host ", host_dot, " rel-err ", rel)
    if rel > 0.05:
        print("FAILED")
        return
    print("fp16-dot-product mojo: all ok")
