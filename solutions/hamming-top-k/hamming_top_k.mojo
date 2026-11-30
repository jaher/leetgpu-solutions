# Hamming Top-K (LeetGPU #122, medium) — Modular Mojo GPU kernels on
# the GB10. k nearest 256-bit codes under Hamming distance; ties by
# lower index (stable). All 32 bits count (raw patterns).
#   dist_kernel: thread per code — 8-word XOR + popcount (bit tricks
#     on Int64 after & 0xFFFFFFFF), dist[i] stored as Int32.
#   select_kernel: ONE thread runs the stable counting sort: 257-bin
#     histogram, prefix bases, then a walk in index order emitting the
#     first k ranks (per-code rank = bucket base + same-bin
#     predecessors, O(N^2) worst case — fine for self-check shapes).
# Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def dist_kernel(cd: Pointer[Int32, MutAnyOrigin],
                q: Pointer[Int32, MutAnyOrigin],
                dist: Pointer[Int32, MutAnyOrigin], N: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(N):
        var acc: Int64 = 0
        var w: Int = 0
        while w < 8:
            var qv = Int64(q.unsafe_offset(w)[]) & 0xFFFFFFFF
            var cv = Int64(cd.unsafe_offset(i * 8 + w)[]) & 0xFFFFFFFF
            var x = qv ^ cv
            x = x - ((x >> 1) & 0x5555555555555555)
            x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
            x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
            acc += (x * 0x0101010101010101) >> 56
            w += 1
        dist.unsafe_offset(i)[] = Int32(acc)


def select_kernel2(dist: Pointer[Int32, MutAnyOrigin],
                   oarr: Pointer[Int32, MutAnyOrigin],
                   hist: Pointer[Int64, MutAnyOrigin],
                   base: Pointer[Int64, MutAnyOrigin],
                   N: Int32, k: Int32):
    var dummy = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if dummy == 0:
        var n = Int(N)
        var kk = Int64(k)
        var b: Int = 0
        while b < 257:
            hist.unsafe_offset(b)[] = 0
            b += 1
        var i: Int = 0
        while i < n:
            hist.unsafe_offset(Int(dist.unsafe_offset(i)[]))[] += 1
            i += 1
        var run: Int64 = 0
        b = 0
        while b < 257:
            base.unsafe_offset(b)[] = run
            run += hist.unsafe_offset(b)[]
            b += 1
        i = 0
        while i < n:
            var d = Int(dist.unsafe_offset(i)[])
            var pred: Int64 = 0
            var j: Int = 0
            while j < i:
                if Int(dist.unsafe_offset(j)[]) == d:
                    pred += 1
                j += 1
            var r = base.unsafe_offset(d)[] + pred
            if r < kk:
                oarr.unsafe_offset(Int(r))[] = Int32(i)
            i += 1


def run_case[N: Int, K: Int](ctx: DeviceContext, kind: Int) raises -> Bool:
    # kind 0: statement ex1; 1: statement ex2; 2: random; 3: identical;
    # 4: extremes
    comptime n = N
    comptime kk = K
    var hcd = ctx.enqueue_create_host_buffer[DType.int32](n * 8)
    var hq = ctx.enqueue_create_host_buffer[DType.int32](8)
    var ho = ctx.enqueue_create_host_buffer[DType.int32](kk)
    ctx.synchronize()
    var rng_state: UInt64 = 0x122122122
    if kind == 0:
        var vals = [1, 2, 3, 0, 0, 0, 0, 0,
                    0, 2, 3, 0, 0, 0, 0, 0,
                    7, 0, 3, 0, 0, 0, 0, 0,
                    1, 3, 2, 0, 0, 0, 0, 0,
                    1, 2, 2, 0, 0, 0, 0, 0]
        for i in range(40):
            hcd[i] = Int32(vals[i])
        hq[0] = 1
        hq[1] = 2
        hq[2] = 3
    elif kind == 1:
        hcd[0] = 1
        hcd[1] = 1
        hcd[8] = 0
        hcd[16] = -1
        hcd[24] = 0
        hcd[30] = 1
        hcd[31] = 1
        hq[0] = 0
    elif kind == 2:
        for i in range(n * 8):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hcd[i] = Int32(rng_state >> 17)
        for i in range(8):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hq[i] = Int32(rng_state >> 17)
    elif kind == 3:
        for i in range(n):
            for w in range(8):
                hcd[i * 8 + w] = Int32(w + 5)
        for w in range(8):
            hq[w] = Int32(w + 5)
    else:
        for w in range(8):
            hcd[w] = Int32(w + 1)
            hcd[8 + w] = -1
            hcd[16 + w] = Int32(w + 1)
        for w in range(8):
            hq[w] = Int32(w + 1)
    # host reference: popcount dist + stable counting sort
    var rdist = ctx.enqueue_create_host_buffer[DType.int32](n)
    var rkeep = ctx.enqueue_create_host_buffer[DType.int32](kk)
    ctx.synchronize()
    for i in range(n):
        var acc: Int64 = 0
        for w in range(8):
            var x = (Int64(hq[w]) & 0xFFFFFFFF) ^ \
                (Int64(hcd[i * 8 + w]) & 0xFFFFFFFF)
            x = x - ((x >> 1) & 0x5555555555555555)
            x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
            x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
            acc += (x * 0x0101010101010101) >> 56
        rdist[i] = Int32(acc)
    var hist = ctx.enqueue_create_host_buffer[DType.int64](257)
    var base = ctx.enqueue_create_host_buffer[DType.int64](257)
    ctx.synchronize()
    for b in range(257):
        hist[b] = 0
    for i in range(n):
        hist[Int(rdist[i])] += 1
    var run: Int64 = 0
    for b in range(257):
        base[b] = run
        run += hist[b]
    var rrank = ctx.enqueue_create_host_buffer[DType.int64](n)
    ctx.synchronize()
    var cnt = ctx.enqueue_create_host_buffer[DType.int64](257)
    ctx.synchronize()
    for b in range(257):
        cnt[b] = 0
    for i in range(n):
        var d = Int(rdist[i])
        rrank[i] = base[d] + cnt[d]
        cnt[d] += 1
    for i in range(kk):
        rkeep[i] = -1
    for i in range(n):
        if rrank[i] < Int64(kk):
            rkeep[Int(rrank[i])] = Int32(i)
    # device path
    var dcd = ctx.enqueue_create_buffer[DType.int32](n * 8)
    var dq = ctx.enqueue_create_buffer[DType.int32](8)
    var do_ = ctx.enqueue_create_buffer[DType.int32](kk)
    var ddist = ctx.enqueue_create_buffer[DType.int32](n)
    var dhist = ctx.enqueue_create_buffer[DType.int64](257)
    var dbase = ctx.enqueue_create_buffer[DType.int64](257)
    var hneg = ctx.enqueue_create_host_buffer[DType.int32](kk)
    ctx.synchronize()
    for i in range(kk):
        hneg[i] = -1
    ctx.enqueue_copy(dst_buf=dcd, src_buf=hcd)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=do_, src_buf=hneg)
    ctx.synchronize()
    ctx.enqueue_function[dist_kernel](dcd, dq, ddist, Int32(n),
        grid_dim=(n + 255) // 256, block_dim=256)
    ctx.enqueue_function[select_kernel2](ddist, do_, dhist, dbase,
        Int32(n), Int32(kk), grid_dim=1, block_dim=1)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(kk):
        if ho[i] != rkeep[i]:
            bad += 1
            if bad <= 3:
                print("  out[", i, "] got ", ho[i], " want ", rkeep[i])
    print("case N=", n, " k=", kk, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[5, 2](ctx, 0):
        print("FAILED")
        return
    if not run_case[4, 2](ctx, 1):
        print("FAILED")
        return
    if not run_case[1, 1](ctx, 2):
        print("FAILED")
        return
    if not run_case[8, 4](ctx, 3):
        print("FAILED")
        return
    if not run_case[3, 3](ctx, 4):
        print("FAILED")
        return
    if not run_case[64, 16](ctx, 2):
        print("FAILED")
        return
    print("hamming-top-k mojo: all ok")
