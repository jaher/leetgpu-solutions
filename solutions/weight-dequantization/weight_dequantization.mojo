# Weight dequantization (LeetGPU #64) — Modular Mojo GPU kernel on the
# GB10. Y[i, j] = X[i, j] * S[i/T, j/T] (tile scales). Mojo 1.2.0,
# max.gpu API. One thread per element; the S index is an integer divide
# (S is tiny — L1-resident).
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def dequant_kernel(x: Pointer[Float32, MutAnyOrigin],
                   s: Pointer[Float32, MutAnyOrigin],
                   y: Pointer[Float32, MutAnyOrigin],
                   m: Int32, n: Int32, sc: Int32, t: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var total = Int(m) * Int(n)
    if tid < total:
        var row = tid // Int(n)
        var col = tid % Int(n)
        var sv = s.unsafe_offset((row // Int(t)) * Int(sc) + (col // Int(t)))[]
        y.unsafe_offset(tid)[] = x.unsafe_offset(tid)[] * sv


def main() raises:
    var ctx = DeviceContext()
    # Case 0: fixed 4x4 with T=2 — scales [[1, 2], [3, 4]] expand to
    # [[1,1,2,2],[1,1,2,2],[3,3,4,4],[3,3,4,4]]; X = all ones
    # -> Y = the expanded S itself.
    comptime m0 = 4
    comptime n0 = 4
    comptime t0 = 2
    var hx = ctx.enqueue_create_host_buffer[DType.float32](m0 * n0)
    var hs = ctx.enqueue_create_host_buffer[DType.float32](4)
    ctx.synchronize()
    for i in range(m0 * n0):
        hx[i] = Float32(1.0)
    hs[0] = Float32(1.0)
    hs[1] = Float32(2.0)
    hs[2] = Float32(3.0)
    hs[3] = Float32(4.0)
    var dx = ctx.enqueue_create_buffer[DType.float32](m0 * n0)
    var ds = ctx.enqueue_create_buffer[DType.float32](4)
    var dy = ctx.enqueue_create_buffer[DType.float32](m0 * n0)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=ds, src_buf=hs)
    var sc0 = ceildiv(n0, t0)
    ctx.enqueue_function[dequant_kernel](dx, ds, dy, Int32(m0), Int32(n0),
        Int32(sc0), Int32(t0),
        grid_dim=ceildiv(m0 * n0, 256), block_dim=256)
    var hy = ctx.enqueue_create_host_buffer[DType.float32](m0 * n0)
    ctx.enqueue_copy(dst_buf=hy, src_buf=dy)
    ctx.synchronize()
    comptime want0 = (1.0, 1.0, 2.0, 2.0,
                      1.0, 1.0, 2.0, 2.0,
                      3.0, 3.0, 4.0, 4.0,
                      3.0, 3.0, 4.0, 4.0)
    var bad = 0
    comptime for i in range(m0 * n0):
        comptime w = want0[i]
        if hy[i] != Float32(w):
            bad += 1
    print("case 0 mismatches ", bad)
    if bad > 0:
        print("FAILED")
        return
    # Case 1: random 517 x 307, T=64 (odd edges), vs host reference
    var m = 517
    var n = 307
    var t = 64
    var ha = ctx.enqueue_create_host_buffer[DType.float32](m * n)
    var sc = ceildiv(n, t)
    var sr = ceildiv(m, t)
    var hsb = ctx.enqueue_create_host_buffer[DType.float32](sr * sc)
    ctx.synchronize()
    var rng_state: UInt64 = 0x554155415
    for i in range(m * n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    for i in range(sr * sc):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hsb[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    var da = ctx.enqueue_create_buffer[DType.float32](m * n)
    var dsb = ctx.enqueue_create_buffer[DType.float32](sr * sc)
    var ddb = ctx.enqueue_create_buffer[DType.float32](m * n)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=dsb, src_buf=hsb)
    ctx.enqueue_function[dequant_kernel](da, dsb, ddb, Int32(m), Int32(n),
        Int32(sc), Int32(t),
        grid_dim=ceildiv(m * n, 256), block_dim=256)
    var hdb = ctx.enqueue_create_host_buffer[DType.float32](m * n)
    ctx.enqueue_copy(dst_buf=hdb, src_buf=ddb)
    ctx.synchronize()
    var worst = Float32(0)
    for r in range(m):
        for col in range(n):
            var want = ha[r * n + col] * hsb[(r // t) * sc + (col // t)]
            var err = hdb[r * n + col] - want
            if err < 0: err = -err
            if err > worst: worst = err
    print("case 1 m=", m, " ok (worst ", worst, ")")
    if worst > 1e-5:
        print("FAILED")
        return
    print("weight-dequantization mojo: all ok")
