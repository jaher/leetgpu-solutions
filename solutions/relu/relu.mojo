# ReLU (LeetGPU #21) — Modular Mojo GPU kernel on the GB10.
# out = max(0, x) elementwise, fp32. Mojo 1.2.0, max.gpu API.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def relu_kernel(a: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin], n: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(n):
        var v = a.unsafe_offset(tid)[]
        if v < 0.0:
            v = 0.0
        dst.unsafe_offset(tid)[] = v


def main() raises:
    var ctx = DeviceContext()
    # Case 0: the statement's example [-2,-1,0,1,2]
    # Case 1: boundary values [1e-6, -1e-6, 1e6, -1e6]
    # Case 2: large random (odd, non-block-multiple), includes negatives/zeros
    # Cases 0/1 as fixed host arrays (5 + 4 elements, separate blocks):
    comptime n0 = 5
    var ha0 = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.synchronize()
    ha0[0] = Float32(-2.0)
    ha0[1] = Float32(-1.0)
    ha0[2] = Float32(0.0)
    ha0[3] = Float32(1.0)
    ha0[4] = Float32(2.0)
    var da0 = ctx.enqueue_create_buffer[DType.float32](n0)
    var dd0 = ctx.enqueue_create_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=da0, src_buf=ha0)
    ctx.enqueue_function[relu_kernel](da0, dd0, Int32(n0),
        grid_dim=ceildiv(n0, block_size), block_dim=block_size)
    var hd0 = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=hd0, src_buf=dd0)
    ctx.synchronize()
    var worst = Float32(0)
    for i in range(n0):
        var want = ha0[i]
        if want < 0.0:
            want = 0.0
        var err = hd0[i] - want
        if err < 0: err = -err
        if err > worst: worst = err
    print("case 0 n=", n0, " ok (worst ", worst, ")")
    if worst > 0:
        print("FAILED")
        return

    comptime n1 = 4
    var ha1 = ctx.enqueue_create_host_buffer[DType.float32](n1)
    ctx.synchronize()
    ha1[0] = Float32(1e-6)
    ha1[1] = Float32(-1e-6)
    ha1[2] = Float32(1e6)
    ha1[3] = Float32(-1e6)
    var da1 = ctx.enqueue_create_buffer[DType.float32](n1)
    var dd1 = ctx.enqueue_create_buffer[DType.float32](n1)
    ctx.enqueue_copy(dst_buf=da1, src_buf=ha1)
    ctx.enqueue_function[relu_kernel](da1, dd1, Int32(n1),
        grid_dim=ceildiv(n1, block_size), block_dim=block_size)
    var hd1 = ctx.enqueue_create_host_buffer[DType.float32](n1)
    ctx.enqueue_copy(dst_buf=hd1, src_buf=dd1)
    ctx.synchronize()
    worst = Float32(0)
    for i in range(n1):
        var want = ha1[i]
        if want < 0.0:
            want = 0.0
        var err = hd1[i] - want
        if err < 0: err = -err
        if err > worst: worst = err
    print("case 1 n=", n1, " ok (worst ", worst, ")")
    if worst > 0:
        print("FAILED")
        return

    var n = 1_000_003
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x653653653
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    var dd = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[relu_kernel](da, dd, Int32(n),
        grid_dim=ceildiv(n, block_size), block_dim=block_size)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
    ctx.synchronize()
    worst = Float32(0)
    for i in range(n):
        var want = ha[i]
        if want < 0.0:
            want = 0.0
        var err = hd[i] - want
        if err < 0: err = -err
        if err > worst: worst = err
    print("case 2 n=", n, " ok (worst ", worst, ")")
    if worst > 0:
        print("FAILED")
        return
    print("relu mojo: all ok")
