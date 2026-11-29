# Interleave arrays (LeetGPU #63) — Modular Mojo GPU kernel on the GB10.
# out[2i] = A[i]; out[2i+1] = B[i]. Mojo 1.2.0, max.gpu API.
# One thread per output pair: two adjacent stores, coalesced reads.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def interleave_kernel(a: Pointer[Float32, MutAnyOrigin],
                      b: Pointer[Float32, MutAnyOrigin],
                      o: Pointer[Float32, MutAnyOrigin], n: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(n):
        o.unsafe_offset(2 * tid)[] = a.unsafe_offset(tid)[]
        o.unsafe_offset(2 * tid + 1)[] = b.unsafe_offset(tid)[]


def main() raises:
    var ctx = DeviceContext()
    # correctness sweep: statement case, N=1, and a large random tail
    var rng_state: UInt64 = 0x1534A534A
    for si in range(3):
        var n: Int
        if si == 0:
            n = 3
        elif si == 1:
            n = 1
        else:
            n = 1_000_003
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
        var d_o = ctx.enqueue_create_buffer[DType.float32](2 * n)
        ctx.enqueue_copy(dst_buf=da, src_buf=ha)
        ctx.enqueue_copy(dst_buf=db, src_buf=hb)
        ctx.enqueue_function[interleave_kernel](da, db, d_o, Int32(n),
            grid_dim=ceildiv(n, block_size), block_dim=block_size)
        var ho = ctx.enqueue_create_host_buffer[DType.float32](2 * n)
        ctx.enqueue_copy(dst_buf=ho, src_buf=d_o)
        ctx.synchronize()
        var worst = Float32(0)
        for i in range(n):
            var e0 = ho[2 * i] - ha[i]
            if e0 < 0: e0 = -e0
            var e1 = ho[2 * i + 1] - hb[i]
            if e1 < 0: e1 = -e1
            if e0 > worst: worst = e0
            if e1 > worst: worst = e1
        print("case ", si, " n=", n, " ok (worst ", worst, ")")
        if worst > 0:
            print("FAILED")
            return
    print("interleave mojo: all ok")
