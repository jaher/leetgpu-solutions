# Sigmoid (LeetGPU #68) — Modular Mojo GPU kernel on the GB10.
# y = 1/(1+exp(-x)). IEEE semantics handle the ±1000 tails: exp overflow
# gives 1/inf = 0 (x very negative) and exp(-inf)=0 gives 1.0 (x very
# positive). Mojo 1.2.0, max.gpu API.
from std.math import ceildiv, exp
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def sigmoid_kernel(x: Pointer[Float32, MutAnyOrigin],
                   y: Pointer[Float32, MutAnyOrigin], n: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(n):
        var v = x.unsafe_offset(tid)[]
        y.unsafe_offset(tid)[] = 1.0 / (1.0 + exp(-v))


def main() raises:
    var ctx = DeviceContext()
    # Case 0: fixed values incl. the ±1000 overflow tails
    comptime n0 = 8
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.synchronize()
    hx[0] = Float32(0.0)
    hx[1] = Float32(1.0)
    hx[2] = Float32(-1.0)
    hx[3] = Float32(2.0)
    hx[4] = Float32(1000.0)
    hx[5] = Float32(-1000.0)
    hx[6] = Float32(100.0)
    hx[7] = Float32(-100.0)
    var dx = ctx.enqueue_create_buffer[DType.float32](n0)
    var dy = ctx.enqueue_create_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[sigmoid_kernel](dx, dy, Int32(n0),
        grid_dim=ceildiv(n0, block_size), block_dim=block_size)
    var hy = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=hy, src_buf=dy)
    ctx.synchronize()
    # host reference in fp64 (exp in fp64 never overflows at 1000)
    var worst = Float32(0)
    for i in range(n0):
        var v = Float64(hx[i])
        var want = Float32(1.0 / (1.0 + exp(-v)))
        var err = hy[i] - want
        if err < 0: err = -err
        if err > worst: worst = err
    print("case 0 ok (worst ", worst, ")")
    if worst > 1e-6:
        print("FAILED")
        return
    # Case 1: large random (odd, non-block-multiple), [-10, 10]
    var n = 1_000_003
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x353C5353C
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    var dd = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[sigmoid_kernel](da, dd, Int32(n),
        grid_dim=ceildiv(n, block_size), block_dim=block_size)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
    ctx.synchronize()
    worst = Float32(0)
    for i in range(n):
        var v = Float64(ha[i])
        var want = Float32(1.0 / (1.0 + exp(-v)))
        var err = hd[i] - want
        if err < 0: err = -err
        if err > worst: worst = err
    print("case 1 n=", n, " ok (worst ", worst, ")")
    if worst > 1e-6:
        print("FAILED")
        return
    print("sigmoid mojo: all ok")
