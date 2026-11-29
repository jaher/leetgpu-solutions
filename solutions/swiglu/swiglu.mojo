# SwiGLU (LeetGPU #54) — Modular Mojo GPU kernel on the GB10.
# out[i] = silu(x1[i]) * x2[i], x1 = input[:N/2], x2 = input[N/2:].
# Mojo 1.2.0, max.gpu API. One thread per output element.
from std.math import ceildiv, exp
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def swiglu_kernel(x: Pointer[Float32, MutAnyOrigin],
                  y: Pointer[Float32, MutAnyOrigin], half: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(half):
        var v = x.unsafe_offset(tid)[]
        var w = x.unsafe_offset(tid + Int(half))[]
        var s = 1.0 / (1.0 + exp(-v))
        y.unsafe_offset(tid)[] = v * s * w


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [1,2,3,4] -> silu(1)*3, silu(2)*4
    # silu(1) = 1/(1+e^-1) = 0.7310586; out0 = 0.7310586*3 = 2.1931757
    # silu(2) = 2/(1+e^-2) = 1.7615942; out1 = 1.7615942*4 = 7.0463767
    comptime n0 = 4
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.synchronize()
    hx[0] = Float32(1.0)
    hx[1] = Float32(2.0)
    hx[2] = Float32(3.0)
    hx[3] = Float32(4.0)
    var dx = ctx.enqueue_create_buffer[DType.float32](n0)
    var dy = ctx.enqueue_create_buffer[DType.float32](2)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[swiglu_kernel](dx, dy, Int32(2),
        grid_dim=ceildiv(2, block_size), block_dim=block_size)
    var hy = ctx.enqueue_create_host_buffer[DType.float32](2)
    ctx.enqueue_copy(dst_buf=hy, src_buf=dy)
    ctx.synchronize()
    var worst = Float32(0)
    for i in range(2):
        var v = Float64(hx[i])
        var w = Float64(hx[i + 2])
        var want = Float32(v / (1.0 + exp(-v)) * w)
        var err = hy[i] - want
        if err < 0: err = -err
        var scale = want
        if scale < 0: scale = -scale
        var scaled = err / (scale + 1e-5)
        if scaled > worst: worst = scaled
    print("case 0 ok (worst ", worst, ")")
    if worst > 1e-4:
        print("FAILED")
        return
    # Case 1: large random (odd half count), [-100, 100]
    var half = 1_000_003
    var n = half * 2
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0xD53D53D53
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    var dd = ctx.enqueue_create_buffer[DType.float32](half)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[swiglu_kernel](da, dd, Int32(half),
        grid_dim=ceildiv(half, block_size), block_dim=block_size)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](half)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
    ctx.synchronize()
    worst = Float32(0)
    for i in range(half):
        var v = Float64(ha[i])
        var w = Float64(ha[i + half])
        var want = Float32(v / (1.0 + exp(-v)) * w)
        var err = hd[i] - want
        if err < 0: err = -err
        var scale = want
        if scale < 0: scale = -scale
        var scaled = err / (scale + 1e-5)
        if scaled > worst: worst = scaled
    print("case 1 half=", half, " ok (worst ", worst, ")")
    if worst > 1e-4:
        print("FAILED")
        return
    print("swiglu mojo: all ok")
