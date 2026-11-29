# Vector addition (LeetGPU #1) — Modular Mojo GPU kernel on the GB10.
# C = A + B elementwise, N up to 100M. Mojo 1.2.0, max.gpu API.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def add_kernel(a: Pointer[Float32, MutAnyOrigin],
               b: Pointer[Float32, MutAnyOrigin],
               dst: Pointer[Float32, MutAnyOrigin], n: Int32):
    var tid = block_idx.x * block_dim.x + thread_idx.x
    if tid < Int(n):
        dst.unsafe_offset(Int(tid))[] = a.unsafe_offset(Int(tid))[] + b.unsafe_offset(Int(tid))[]


def main() raises:
    # correctness sweep: the statement's examples + a large tail case
    var ctx = DeviceContext()
    var rng_state: UInt64 = 0x153153153
    for si in range(3):
        var n: Int
        if si == 0:
            n = 4
        elif si == 1:
            n = 3
        else:
            n = 25_000_000
        comptime layout = row_major[1]()
        var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
        var hb = ctx.enqueue_create_host_buffer[DType.float32](n)
        ctx.synchronize()
        for i in range(n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hb[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
        var da = ctx.enqueue_create_buffer[DType.float32](n)
        var db = ctx.enqueue_create_buffer[DType.float32](n)
        var dd = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_copy(dst_buf=da, src_buf=ha)
        ctx.enqueue_copy(dst_buf=db, src_buf=hb)
        ctx.enqueue_function[add_kernel](da, db, dd, Int32(n),
                                         grid_dim=ceildiv(n, block_size),
                                         block_dim=block_size)
        var hd = ctx.enqueue_create_host_buffer[DType.float32](n)
        ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
        ctx.synchronize()
        var worst = Float32(0)
        for i in range(n):
            var want = ha[i] + hb[i]
            var err = hd[i] - want
            if err < 0: err = -err
            if err > worst: worst = err
            if err > 1e-6:
                print("FAIL at ", i, ": got ", hd[i], " want ", want)
                return
        print("case ", si, " n=", n, " ok (worst ", worst, ")")
    print("vector-addition mojo: all ok")
