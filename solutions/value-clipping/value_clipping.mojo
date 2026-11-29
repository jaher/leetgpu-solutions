# Value clipping (LeetGPU #62) — Modular Mojo GPU kernel on the GB10.
# out = min(max(x, lo), hi) with scalar bounds. Mojo 1.2.0, max.gpu API.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def clamp_kernel(x: Pointer[Float32, MutAnyOrigin],
                 y: Pointer[Float32, MutAnyOrigin],
                 lo: Float32, hi: Float32, n: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(n):
        var v = x.unsafe_offset(tid)[]
        if v < lo:
            v = lo
        if v > hi:
            v = hi
        y.unsafe_offset(tid)[] = v


def main() raises:
    var ctx = DeviceContext()
    # Case 0: fixed values with lo=0, hi=3.5
    comptime n0 = 4
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.synchronize()
    hx[0] = Float32(1.5)
    hx[1] = Float32(-2.0)
    hx[2] = Float32(3.0)
    hx[3] = Float32(4.5)
    var dx = ctx.enqueue_create_buffer[DType.float32](n0)
    var dy = ctx.enqueue_create_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[clamp_kernel](dx, dy, Float32(0.0), Float32(3.5), Int32(n0),
        grid_dim=ceildiv(n0, block_size), block_dim=block_size)
    var hy = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=hy, src_buf=dy)
    ctx.synchronize()
    comptime want0 = (1.5, 0.0, 3.0, 3.5)
    var worst = Float32(0)
    comptime for i in range(n0):
        comptime w = want0[i]
        var err = hy[i] - Float32(w)
        if err < 0: err = -err
        if err > worst: worst = err
    print("case 0 ok (worst ", worst, ")")
    if worst > 0:
        print("FAILED")
        return
    # Case 1: large random, lo=-51.24 hi=39.51 (odd, non-block-multiple)
    var n = 1_000_003
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0xF53F53F53
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    var dd = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[clamp_kernel](da, dd, Float32(-51.24), Float32(39.51), Int32(n),
        grid_dim=ceildiv(n, block_size), block_dim=block_size)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
    ctx.synchronize()
    worst = Float32(0)
    for i in range(n):
        var v = ha[i]
        var want = v
        if want < Float32(-51.24):
            want = Float32(-51.24)
        if want > Float32(39.51):
            want = Float32(39.51)
        var err = hd[i] - want
        if err < 0: err = -err
        if err > worst: worst = err
    print("case 1 n=", n, " ok (worst ", worst, ")")
    if worst > 0:
        print("FAILED")
        return
    print("value-clipping mojo: all ok")
