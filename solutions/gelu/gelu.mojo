# GELU (LeetGPU #124) — Modular Mojo GPU kernel on the GB10.
# Exact erf formulation: y = 0.5*x*(1 + erf(x/sqrt(2))). Mojo 1.2.0.
# erf is in std.math (device-callable in kernels in Mojo 1.2).
from std.math import ceildiv, erf
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def gelu_kernel(x: Pointer[Float32, MutAnyOrigin],
                y: Pointer[Float32, MutAnyOrigin], n: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(n):
        var v = x.unsafe_offset(tid)[]
        var e = erf(v * Float32(0.7071067811865476))
        y.unsafe_offset(tid)[] = 0.5 * v * (1.0 + e)


def main() raises:
    var ctx = DeviceContext()
    # Case 0: fixed sign/magnitude pattern, host reference via erf
    comptime n0 = 8
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.synchronize()
    hx[0] = Float32(0.5)
    hx[1] = Float32(-0.5)
    hx[2] = Float32(1.5)
    hx[3] = Float32(-1.5)
    hx[4] = Float32(3.0)
    hx[5] = Float32(-3.0)
    hx[6] = Float32(0.0)
    hx[7] = Float32(7.0)
    var dx = ctx.enqueue_create_buffer[DType.float32](n0)
    var dy = ctx.enqueue_create_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[gelu_kernel](dx, dy, Int32(n0),
        grid_dim=ceildiv(n0, block_size), block_dim=block_size)
    var hy = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=hy, src_buf=dy)
    ctx.synchronize()
    var worst = Float32(0)
    for i in range(n0):
        var v = hx[i]
        var want = 0.5 * v * (1.0 + erf(v * Float32(0.7071067811865476)))
        var err = hy[i] - Float32(want)
        if err < 0: err = -err
        var scale = want
        if scale < 0: scale = -scale
        var scaled = err / (scale + 1e-5)
        if scaled > worst: worst = scaled
    print("case 0 n=", n0, " ok (worst ", worst, ")")
    if worst > 1e-4:
        print("FAILED")
        return
    # Case 1: large random (odd, non-block-multiple)
    var n = 1_000_003
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0xB53B53B53
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    var dd = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[gelu_kernel](da, dd, Int32(n),
        grid_dim=ceildiv(n, block_size), block_dim=block_size)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
    ctx.synchronize()
    worst = Float32(0)
    for i in range(n):
        var v = ha[i]
        var want = 0.5 * v * (1.0 + erf(v * Float32(0.7071067811865476)))
        var err = hd[i] - Float32(want)
        if err < 0: err = -err
        var scale = want
        if scale < 0: scale = -scale
        var scaled = err / (scale + 1e-5)
        if scaled > worst: worst = scaled
    print("case 1 n=", n, " ok (worst ", worst, ")")
    if worst > 1e-4:
        print("FAILED")
        return
    print("gelu mojo: all ok")
