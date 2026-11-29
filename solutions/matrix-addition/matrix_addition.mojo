# Matrix addition (LeetGPU #8) — Modular Mojo GPU kernel on the GB10.
# C(N,N) = A + B fp32; contiguous, flat one-thread-per-element.
# Mojo 1.2.0, max.gpu API.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def add_kernel(a: Pointer[Float32, MutAnyOrigin],
               b: Pointer[Float32, MutAnyOrigin],
               c: Pointer[Float32, MutAnyOrigin], total: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(total):
        c.unsafe_offset(tid)[] = a.unsafe_offset(tid)[] + b.unsafe_offset(tid)[]


def main() raises:
    var ctx = DeviceContext()
    # correctness sweep: 2x2 statement case, odd size, 1M tail
    var rng_state: UInt64 = 0x553E553E5
    for si in range(3):
        var n: Int
        if si == 0:
            n = 2
        elif si == 1:
            n = 517
        else:
            n = 1000
        var total = n * n
        var ha = ctx.enqueue_create_host_buffer[DType.float32](total)
        var hb = ctx.enqueue_create_host_buffer[DType.float32](total)
        ctx.synchronize()
        for i in range(total):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hb[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
        var da = ctx.enqueue_create_buffer[DType.float32](total)
        var db = ctx.enqueue_create_buffer[DType.float32](total)
        var dc = ctx.enqueue_create_buffer[DType.float32](total)
        ctx.enqueue_copy(dst_buf=da, src_buf=ha)
        ctx.enqueue_copy(dst_buf=db, src_buf=hb)
        ctx.enqueue_function[add_kernel](da, db, dc, Int32(total),
            grid_dim=ceildiv(total, block_size), block_dim=block_size)
        var hc = ctx.enqueue_create_host_buffer[DType.float32](total)
        ctx.enqueue_copy(dst_buf=hc, src_buf=dc)
        ctx.synchronize()
        var worst = Float32(0)
        for i in range(total):
            var err = hc[i] - (ha[i] + hb[i])
            if err < 0: err = -err
            if err > worst: worst = err
        print("case ", si, " n=", n, " ok (worst ", worst, ")")
        if worst > 0:
            print("FAILED")
            return
    print("matrix-addition mojo: all ok")
