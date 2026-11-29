# Leaky ReLU (LeetGPU #23) — Modular Mojo GPU kernel on the GB10.
# f(x) = x if x > 0 else 0.01*x, fp32. Mojo 1.2.0, max.gpu API.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def leaky_relu_kernel(a: Pointer[Float32, MutAnyOrigin],
                      dst: Pointer[Float32, MutAnyOrigin], n: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(n):
        var v = a.unsafe_offset(tid)[]
        if v <= 0.0:
            # spec: f(x) = x if x > 0 else 0.01*x — 0 maps to 0*0.01 = 0
            v = 0.01 * v
        dst.unsafe_offset(tid)[] = v


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [1, -2, 3, -4] -> [1, -0.02, 3, -0.04]
    comptime n0 = 4
    var ha0 = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.synchronize()
    ha0[0] = Float32(1.0)
    ha0[1] = Float32(-2.0)
    ha0[2] = Float32(3.0)
    ha0[3] = Float32(-4.0)
    var da0 = ctx.enqueue_create_buffer[DType.float32](n0)
    var dd0 = ctx.enqueue_create_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=da0, src_buf=ha0)
    ctx.enqueue_function[leaky_relu_kernel](da0, dd0, Int32(n0),
        grid_dim=ceildiv(n0, block_size), block_dim=block_size)
    var hd0 = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=hd0, src_buf=dd0)
    ctx.synchronize()
    var worst = Float32(0)
    # expected: [1, -0.02, 3, -0.04] — compare via literal constants
    comptime want0 = (1.0, -0.02, 3.0, -0.04)
    comptime for i in range(n0):
        comptime wi = want0[i]
        var err = hd0[i] - Float32(wi)
        if err < 0: err = -err
        if err > worst: worst = err
    print("case 0 n=", n0, " ok (worst ", worst, ")")
    if worst > 1e-6:
        print("FAILED")
        return
    # Case 1: large random (odd, non-block-multiple) vs host reference
    var n = 1_000_003
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x753753753
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    var dd = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[leaky_relu_kernel](da, dd, Int32(n),
        grid_dim=ceildiv(n, block_size), block_dim=block_size)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
    ctx.synchronize()
    worst = Float32(0)
    for i in range(n):
        var want = ha[i]
        if want <= 0.0:
            want = 0.01 * want
        var err = hd[i] - want
        if err < 0: err = -err
        if err > worst: worst = err
    print("case 1 n=", n, " ok (worst ", worst, ")")
    if worst > 1e-6:
        print("FAILED")
        return
    print("leaky-relu mojo: all ok")
