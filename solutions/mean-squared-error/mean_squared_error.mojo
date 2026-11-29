# Mean squared error (LeetGPU #27) — Modular Mojo GPU kernels on the GB10.
# mse[0] = mean((p - t)^2). Mojo 1.2.0, max.gpu API. Two-kernel partials
# scheme (no float atomics — reduction round): per-block (diff^2) sums
# into per-lane slots, one-block column reduce, host folds + divides by n.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def sqsum_kernel(p: Pointer[Float32, MutAnyOrigin],
                 t: Pointer[Float32, MutAnyOrigin],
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
        var d = p.unsafe_offset(i)[] - t.unsafe_offset(i)[]
        acc += d * d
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
    # Case 0: statement example [1,2,3,4] vs [1.5,...,4.5] -> mean(0.25) = 0.25
    comptime n0 = 4
    var hp = ctx.enqueue_create_host_buffer[DType.float32](n0)
    var ht = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.synchronize()
    hp[0] = Float32(1.0)
    hp[1] = Float32(2.0)
    hp[2] = Float32(3.0)
    hp[3] = Float32(4.0)
    ht[0] = Float32(1.5)
    ht[1] = Float32(2.5)
    ht[2] = Float32(3.5)
    ht[3] = Float32(4.5)
    var nb0 = ceildiv(n0, block_size)
    var dp = ctx.enqueue_create_buffer[DType.float32](n0)
    var dt = ctx.enqueue_create_buffer[DType.float32](n0)
    var dpp = ctx.enqueue_create_buffer[DType.float32](nb0 * block_size)
    var dr = ctx.enqueue_create_buffer[DType.float32](block_size)
    ctx.enqueue_copy(dst_buf=dp, src_buf=hp)
    ctx.enqueue_copy(dst_buf=dt, src_buf=ht)
    ctx.enqueue_function[sqsum_kernel](dp, dt, dpp, Int32(n0),
        grid_dim=nb0, block_dim=block_size)
    ctx.enqueue_function[colsum_kernel](dpp, dr, Int32(nb0),
        grid_dim=1, block_dim=block_size)
    var hr = ctx.enqueue_create_host_buffer[DType.float32](block_size)
    ctx.enqueue_copy(dst_buf=hr, src_buf=dr)
    ctx.synchronize()
    var total: Float64 = 0.0
    for i in range(block_size):
        total += Float64(hr[i])
    var mse = total / Float64(n0)
    var err = abs(Float32(mse) - Float32(0.25))
    print("case 0 mse ", mse, " (want 0.25) err ", err)
    if err > 1e-5:
        print("FAILED")
        return
    # Case 1: large random (odd), [-1000, 1000]
    var n = 1_000_003
    var hp1 = ctx.enqueue_create_host_buffer[DType.float32](n)
    var ht1 = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0xA540A540A
    var host_sq: Float64 = 0.0
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hp1[i] = Float32((rng_state >> 33) % 2000) - 1000.0
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ht1[i] = Float32((rng_state >> 33) % 2000) - 1000.0
        var d = Float64(hp1[i]) - Float64(ht1[i])
        host_sq += d * d
    var nb = ceildiv(n, block_size)
    var dp1 = ctx.enqueue_create_buffer[DType.float32](n)
    var dt1 = ctx.enqueue_create_buffer[DType.float32](n)
    var dpp1 = ctx.enqueue_create_buffer[DType.float32](nb * block_size)
    var dr1 = ctx.enqueue_create_buffer[DType.float32](block_size)
    ctx.enqueue_copy(dst_buf=dp1, src_buf=hp1)
    ctx.enqueue_copy(dst_buf=dt1, src_buf=ht1)
    ctx.enqueue_function[sqsum_kernel](dp1, dt1, dpp1, Int32(n),
        grid_dim=nb, block_dim=block_size)
    ctx.enqueue_function[colsum_kernel](dpp1, dr1, Int32(nb),
        grid_dim=1, block_dim=block_size)
    var hr1 = ctx.enqueue_create_host_buffer[DType.float32](block_size)
    ctx.enqueue_copy(dst_buf=hr1, src_buf=dr1)
    ctx.synchronize()
    total = 0.0
    for i in range(block_size):
        total += Float64(hr1[i])
    var mse1 = total / Float64(n)
    var want = host_sq / Float64(n)
    var rel = abs(Float32(mse1) - Float32(want)) / Float32(want)
    print("case 1 n=", n, " mse ", mse1, " want ", want, " rel-err ", rel)
    if rel > 1e-4:
        print("FAILED")
        return
    print("mean-squared-error mojo: all ok")
