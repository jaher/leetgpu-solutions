# Grouped GEMM (LeetGPU #99) — Modular Mojo GPU kernel on the GB10.
# C[s:e] = A[s:e] @ B[g] per contiguous group; offsets live on device
# and each thread finds its group via binary search over group_offsets
# (log2(65) probes) — empty groups naturally write nothing. One THREAD
# per (m, n): fp64 fold of A[m,:]·B[g][:,n] over K. No atomics.
# Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def gmm_kernel(a: Pointer[Float32, MutAnyOrigin],
               b: Pointer[Float32, MutAnyOrigin],
               off: Pointer[Int32, MutAnyOrigin],
               c: Pointer[Float32, MutAnyOrigin],
               G: Int32, K: Int32, N: Int32):
    var m = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(block_idx.y)
    var Gd = Int(G)
    var lo: Int = 0
    var hi: Int = Gd
    while lo < hi:
        var mid = (lo + hi) // 2
        if Int(off.unsafe_offset(mid + 1)[]) <= m:
            lo = mid + 1
        else:
            hi = mid
    var g = lo
    var s = Int(off.unsafe_offset(g)[])
    var e = Int(off.unsafe_offset(g + 1)[])
    if m >= s and m < e:
        var acc: Float64 = 0.0
        var k: Int = 0
        while k < Int(K):
            acc += Float64(a.unsafe_offset(m * Int(K) + k)[]) * Float64(
                b.unsafe_offset((g * Int(K) + k) * Int(N) + n)[])
            k += 1
        c.unsafe_offset(m * Int(N) + n)[] = Float32(acc)


def run_case(ctx: DeviceContext, seed: UInt64,
        o0: Int, o1: Int, o2: Int, o3: Int, o4: Int, o5: Int, o6: Int,
        o7: Int, o8: Int, mtotal: Int, G: Int, K: Int, N: Int,
        kind: Int) raises -> Bool:
    # offsets are prefilled by the caller (a host-buffer pointer passed
    # across a function that allocates more host buffers read garbage —
    # the allocator reuses memory; fill offsets at the call site)
    var na = mtotal * K
    var nb = G * K * N
    var nc = mtotal * N
    var ha = ctx.enqueue_create_host_buffer[DType.float32](na)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](nb)
    var hc = ctx.enqueue_create_host_buffer[DType.float32](nc)
    var hoff = ctx.enqueue_create_host_buffer[DType.int32](G + 1)
    ctx.synchronize()
    # offsets passed as scalar Int parameters (host-buffer pointers are
    # not stable across intervening host allocations — pooled memory
    # reads back garbage; scalars sidestep the lifetime issue entirely)
    hoff[0] = Int32(o0)
    hoff[1] = Int32(o1)
    if G > 1:
        hoff[2] = Int32(o2)
    if G > 2:
        hoff[3] = Int32(o3)
    if G > 3:
        hoff[4] = Int32(o4)
    if G > 4:
        hoff[5] = Int32(o5)
    if G > 5:
        hoff[6] = Int32(o6)
    if G > 6:
        hoff[7] = Int32(o7)
    if G > 7:
        hoff[8] = Int32(o8)
    var rng_state: UInt64 = seed
    for i in range(na):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        if kind == 1:
            ha[i] = 0.0
        elif kind == 2:
            ha[i] = -(Float32((rng_state >> 33) % 1000) / 1000.0 * 0.9 + 0.1)
        else:
            ha[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    for i in range(nb):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hb[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](nc)
    ctx.synchronize()
    for g in range(G):
        var s = Int(hoff[g])
        var e = Int(hoff[g + 1])
        for m in range(s, e):
            for n in range(N):
                var acc2: Float64 = 0.0
                for k in range(K):
                    acc2 += Float64(ha[m * K + k]) * Float64(
                        hb[(g * K + k) * N + n])
                href[m * N + n] = acc2
    var da = ctx.enqueue_create_buffer[DType.float32](na)
    var db = ctx.enqueue_create_buffer[DType.float32](nb)
    var dc = ctx.enqueue_create_buffer[DType.float32](nc)
    var doff = ctx.enqueue_create_buffer[DType.int32](G + 1)
    # zero C: rows in empty groups / unwritten contract is "only group
    # rows written" — but the CUDA harness prefills C with the reference
    # compare over ALL rows; rows outside any group can't exist (offsets
    # cover [0, M)), so every row gets written exactly once. Still zero
    # for determinism.
    var hzero = ctx.enqueue_create_host_buffer[DType.float32](nc)
    ctx.synchronize()
    for i in range(nc):
        hzero[i] = 0.0
    ctx.enqueue_copy(dst_buf=dc, src_buf=hzero)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.enqueue_copy(dst_buf=doff, src_buf=hoff)
    ctx.synchronize()
    ctx.enqueue_function[gmm_kernel](da, db, doff, dc, Int32(G), Int32(K),
        Int32(N), grid_dim=(mtotal, N), block_dim=1)
    ctx.enqueue_copy(dst_buf=hc, src_buf=dc)
    ctx.synchronize()
    var bad = 0
    for i in range(nc):
        var got = Float64(hc[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-4 + 1e-4 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case G=", G, " M=", mtotal, " K=", K, " N=", N,
          " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    # offsets passed as scalars: (o0..o8, mtotal, G, K, N, kind)
    if not run_case(ctx, 0x1111111, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 4, 4, 0):
        print("FAILED")
        return
    if not run_case(ctx, 0x2222222, 0, 3, 6, 0, 0, 0, 0, 0, 0, 6, 2, 8, 8, 1):
        print("FAILED")
        return
    if not run_case(ctx, 0x3333333, 0, 0, 4, 4, 6, 6, 0, 0, 0, 6, 5, 8, 8, 0):
        print("FAILED")
        return
    if not run_case(ctx, 0x4444444, 0, 4, 16, 36, 44, 76, 78, 94, 100,
            100, 8, 64, 64, 0):
        print("FAILED")
        return
    if not run_case(ctx, 0x5555555, 0, 7, 18, 31, 0, 0, 0, 0, 0,
            31, 3, 33, 27, 0):
        print("FAILED")
        return
    print("grouped-gemm mojo: all ok")
