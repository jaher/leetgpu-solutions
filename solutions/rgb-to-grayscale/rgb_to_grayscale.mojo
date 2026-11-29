# RGB to grayscale (LeetGPU #66) — Modular Mojo GPU kernel on the GB10.
# gray[p] = 0.299*R + 0.587*G + 0.114*B; flat RGB input, one thread per
# pixel (strided loads at 3p, 3p+1, 3p+2). Mojo 1.2.0, max.gpu API.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def grayscale_kernel(x: Pointer[Float32, MutAnyOrigin],
                     y: Pointer[Float32, MutAnyOrigin], n: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(n):
        var p = 3 * tid
        var r = x.unsafe_offset(p)[]
        var g = x.unsafe_offset(p + 1)[]
        var b = x.unsafe_offset(p + 2)[]
        y.unsafe_offset(tid)[] = 0.299 * r + 0.587 * g + 0.114 * b


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example (red/green/blue/gray pixels)
    comptime n0 = 4
    var hx = ctx.enqueue_create_host_buffer[DType.float32](12)
    ctx.synchronize()
    hx[0] = Float32(255.0)
    hx[1] = Float32(0.0)
    hx[2] = Float32(0.0)
    hx[3] = Float32(0.0)
    hx[4] = Float32(255.0)
    hx[5] = Float32(0.0)
    hx[6] = Float32(0.0)
    hx[7] = Float32(0.0)
    hx[8] = Float32(255.0)
    hx[9] = Float32(128.0)
    hx[10] = Float32(128.0)
    hx[11] = Float32(128.0)
    var dx = ctx.enqueue_create_buffer[DType.float32](12)
    var dy = ctx.enqueue_create_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[grayscale_kernel](dx, dy, Int32(n0),
        grid_dim=ceildiv(n0, block_size), block_dim=block_size)
    var hy = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=hy, src_buf=dy)
    ctx.synchronize()
    # want: red -> 76.245, green -> 149.685, blue -> 29.07, gray -> 128
    comptime want0 = (76.245, 149.685, 29.07, 128.0)
    var worst = Float32(0)
    comptime for i in range(n0):
        comptime w = want0[i]
        var err = hy[i] - Float32(w)
        if err < 0: err = -err
        if err > worst: worst = err
    print("case 0 ok (worst ", worst, ")")
    if worst > 1e-3:
        print("FAILED")
        return
    # Case 1: large random (odd count), [0, 256)
    var n = 1_000_003
    var ha = ctx.enqueue_create_host_buffer[DType.float32](3 * n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x253B5253B
    for i in range(3 * n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 256)
    var da = ctx.enqueue_create_buffer[DType.float32](3 * n)
    var dd = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[grayscale_kernel](da, dd, Int32(n),
        grid_dim=ceildiv(n, block_size), block_dim=block_size)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
    ctx.synchronize()
    worst = Float32(0)
    for i in range(n):
        var p = 3 * i
        var want = 0.299 * ha[p] + 0.587 * ha[p + 1] + 0.114 * ha[p + 2]
        var err = hd[i] - Float32(want)
        if err < 0: err = -err
        if err > worst: worst = err
    print("case 1 n=", n, " ok (worst ", worst, ")")
    if worst > 1e-2:
        print("FAILED")
        return
    print("rgb-to-grayscale mojo: all ok")
