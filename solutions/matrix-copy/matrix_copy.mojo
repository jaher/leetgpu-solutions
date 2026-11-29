# Matrix copy (LeetGPU #31) — Modular Mojo GPU kernel on the GB10.
# B(N,N) = A(N,N) fp32 — contiguous, so a flat one-thread-per-element copy
# is a memcpy. Mojo 1.2.0, max.gpu API.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def copy_kernel(a: Pointer[Float32, MutAnyOrigin],
                b: Pointer[Float32, MutAnyOrigin], total: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(total):
        b.unsafe_offset(tid)[] = a.unsafe_offset(tid)[]


def main() raises:
    var ctx = DeviceContext()
    # correctness sweep: 2x2 statement case, odd size, and a 1M tail
    var rng_state: UInt64 = 0x953953953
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
        ctx.synchronize()
        for i in range(total):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
        var da = ctx.enqueue_create_buffer[DType.float32](total)
        var db = ctx.enqueue_create_buffer[DType.float32](total)
        ctx.enqueue_copy(dst_buf=da, src_buf=ha)
        ctx.enqueue_function[copy_kernel](da, db, Int32(total),
            grid_dim=ceildiv(total, block_size), block_dim=block_size)
        var hb = ctx.enqueue_create_host_buffer[DType.float32](total)
        ctx.enqueue_copy(dst_buf=hb, src_buf=db)
        ctx.synchronize()
        var worst = Float32(0)
        for i in range(total):
            var err = hb[i] - ha[i]
            if err < 0: err = -err
            if err > worst: worst = err
        print("case ", si, " n=", n, " ok (worst ", worst, ")")
        if worst > 0:
            print("FAILED")
            return
    print("matrix-copy mojo: all ok")
