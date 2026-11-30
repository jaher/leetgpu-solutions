# Parallel merge (LeetGPU #71) — Modular Mojo GPU kernel on the GB10.
# merge sorted A(M), B(N) into sorted C(M+N), exact, A-first ties.
# Counting merge: per-element rank via binary search over the other
# array (one thread per element), then a scatter kernel writes by rank.
# A[i] rank = i + count(b < a[i]); B[j] rank = j + count(a <= b[j]).
# Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx


def rank_a_kernel(a: Pointer[Float32, MutAnyOrigin],
                  b: Pointer[Float32, MutAnyOrigin],
                  rank: Pointer[Int64, MutAnyOrigin],
                  m: Int32, n: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(m):
        var av = a.unsafe_offset(i)[]
        var lo: Int32 = 0
        var hi: Int32 = n
        while lo < hi:
            var mid = (lo + hi) // 2
            if b.unsafe_offset(mid)[] < av:
                lo = mid + 1
            else:
                hi = mid
        rank.unsafe_offset(i)[] = Int64(i + Int(lo))


def rank_b_kernel(a: Pointer[Float32, MutAnyOrigin],
                  b: Pointer[Float32, MutAnyOrigin],
                  rank: Pointer[Int64, MutAnyOrigin],
                  m: Int32, n: Int32):
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j < Int(n):
        var bv = b.unsafe_offset(j)[]
        var lo: Int32 = 0
        var hi: Int32 = m
        while lo < hi:
            var mid = (lo + hi) // 2
            if a.unsafe_offset(mid)[] <= bv:
                lo = mid + 1
            else:
                hi = mid
        rank.unsafe_offset(Int(m) + j)[] = Int64(j + Int(lo))


def scatter_kernel(x: Pointer[Float32, MutAnyOrigin],
                   rank: Pointer[Int64, MutAnyOrigin],
                   o: Pointer[Float32, MutAnyOrigin], cnt: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(cnt):
        o.unsafe_offset(Int(rank.unsafe_offset(i)[]))[] = x.unsafe_offset(i)[]


def run_case[m: Int, n: Int](ctx: DeviceContext, seed: UInt64) raises -> Bool:
    var ha = ctx.enqueue_create_host_buffer[DType.float32](m)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    var ra: Float64 = 0.0
    var rb: Float64 = 0.0
    for i in range(m):
        rng_state = rng_state * 1664525 + 1013904223
        ra += Float64((rng_state >> 8) & 0xFF) / 256.0
        ha[i] = Float32(ra)
    for i in range(n):
        rng_state = rng_state * 1664525 + 1013904223
        rb += Float64((rng_state >> 8) & 0xFF) / 256.0 + 0.5
        hb[i] = Float32(rb)
    var da = ctx.enqueue_create_buffer[DType.float32](m)
    var db = ctx.enqueue_create_buffer[DType.float32](n)
    var drank = ctx.enqueue_create_buffer[DType.int64](m + n)
    var dc = ctx.enqueue_create_buffer[DType.float32](m + n)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    # concat source for the scatter: da followed by db — scatter reads x[i]
    # with i < m from da and i >= m from db; simplest: a device concat
    # buffer
    var hsrc = ctx.enqueue_create_host_buffer[DType.float32](m + n)
    ctx.synchronize()
    for i in range(m):
        hsrc[i] = ha[i]
    for i in range(n):
        hsrc[m + i] = hb[i]
    var dsrc = ctx.enqueue_create_buffer[DType.float32](m + n)
    ctx.enqueue_copy(dst_buf=dsrc, src_buf=hsrc)
    ctx.enqueue_function[rank_a_kernel](da, db, drank, Int32(m), Int32(n),
        grid_dim=ceildiv(m, 256), block_dim=256)
    ctx.enqueue_function[rank_b_kernel](da, db, drank, Int32(m), Int32(n),
        grid_dim=ceildiv(n, 256), block_dim=256)
    ctx.enqueue_function[scatter_kernel](dsrc, drank, dc, Int32(m + n),
        grid_dim=ceildiv(m + n, 256), block_dim=256)
    var hc = ctx.enqueue_create_host_buffer[DType.float32](m + n)
    ctx.enqueue_copy(dst_buf=hc, src_buf=dc)
    ctx.synchronize()
    # host reference merge (A-first ties)
    var bad = 0
    var ia = 0
    var ib = 0
    var oc = 0
    while ia < m and ib < n:
        var want = Float64(ha[ia])
        if Float64(ha[ia]) <= Float64(hb[ib]):
            want = Float64(ha[ia])
            ia += 1
        else:
            want = Float64(hb[ib])
            ib += 1
        if Float64(hc[oc]) != want:
            bad += 1
        oc += 1
    while ia < m:
        if Float64(hc[oc]) != Float64(ha[ia]):
            bad += 1
        ia += 1
        oc += 1
    while ib < n:
        if Float64(hc[oc]) != Float64(hb[ib]):
            bad += 1
        ib += 1
        oc += 1
    print("case M=", m, " N=", n, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 1](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[2, 3](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[128, 256](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[100000, 7](ctx, 0x4444444):
        print("FAILED")
        return
    print("parallel-merge mojo: all ok")
