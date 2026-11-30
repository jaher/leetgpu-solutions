# Variable-Length Causal Attention (LeetGPU #102) — Modular Mojo GPU
# kernel on the GB10. Packed varlen causal self-attention: Q/K/V (T, d),
# cu_seqlens (S+1) on device. One THREAD per query token: finds its
# sequence by scanning cu_seqlens (S <= 256), then two-pass softmax
# over its allowed keys [seq_start, seq_start + p] — rowmax pass,
# denominator pass (its OWN pass, the GQA #80 dsum-scope lesson), then
# the output pass per d element with scores recomputed. fp64
# accumulation. Mojo 1.2.0, max.gpu.
from std.math import ceildiv, exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def attn_kernel(q: Pointer[Float32, MutAnyOrigin],
                k: Pointer[Float32, MutAnyOrigin],
                v: Pointer[Float32, MutAnyOrigin],
                cu: Pointer[Int32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                d: Int32):
    var t = Int(block_idx.x)
    var scale = 1.0 / sqrt(Float64(d))
    # find this token's sequence (cu is non-decreasing, cu[S] = T)
    var s: Int = 0
    while Int(cu.unsafe_offset(s + 1)[]) <= t:
        s += 1
    var st = Int(cu.unsafe_offset(s)[])
    var p = t - st                       # in-sequence position
    var nkeys = p + 1                    # causal: keys 0..p of the sequence
    # pass 1: row max
    var m: Float64 = -1e30
    var j: Int = 0
    while j < nkeys:
        var acc: Float64 = 0.0
        var e: Int = 0
        while e < Int(d):
            acc += Float64(q.unsafe_offset(t * Int(d) + e)[]) * Float64(
                k.unsafe_offset((st + j) * Int(d) + e)[])
            e += 1
        var sc = acc * scale
        if sc > m:
            m = sc
        j += 1
    # pass 2: denominator
    var dsum: Float64 = 0.0
    j = 0
    while j < nkeys:
        var acc: Float64 = 0.0
        var e: Int = 0
        while e < Int(d):
            acc += Float64(q.unsafe_offset(t * Int(d) + e)[]) * Float64(
                k.unsafe_offset((st + j) * Int(d) + e)[])
            e += 1
        dsum += exp(acc * scale - m)
        j += 1
    # pass 3: output per d element
    var e: Int = 0
    while e < Int(d):
        var acc: Float64 = 0.0
        j = 0
        while j < nkeys:
            var acc2: Float64 = 0.0
            var ee: Int = 0
            while ee < Int(d):
                acc2 += Float64(q.unsafe_offset(t * Int(d) + ee)[]) * Float64(
                    k.unsafe_offset((st + j) * Int(d) + ee)[])
                ee += 1
            acc += exp(acc2 * scale - m) * Float64(
                v.unsafe_offset((st + j) * Int(d) + e)[])
            j += 1
        o.unsafe_offset(t * Int(d) + e)[] = Float32(acc / dsum)
        e += 1


def run_case(ctx: DeviceContext, seed: UInt64,
        o0: Int, o1: Int, o2: Int, o3: Int, o4: Int, o5: Int, o6: Int,
        o7: Int, o8: Int, o9: Int, S: Int, d: Int, kind: Int) raises -> Bool:
    # lengths o0..o9 (S of them used); cu built host-side
    var T = 0
    var lens = ctx.enqueue_create_host_buffer[DType.int32](S)
    var hcu = ctx.enqueue_create_host_buffer[DType.int32](S + 1)
    ctx.synchronize()
    var raw = ctx.enqueue_create_host_buffer[DType.int32](10)
    ctx.synchronize()
    raw[0] = Int32(o0)
    raw[1] = Int32(o1)
    raw[2] = Int32(o2)
    raw[3] = Int32(o3)
    raw[4] = Int32(o4)
    raw[5] = Int32(o5)
    raw[6] = Int32(o6)
    raw[7] = Int32(o7)
    raw[8] = Int32(o8)
    raw[9] = Int32(o9)
    var acc: Int32 = 0
    hcu[0] = 0
    for s in range(S):
        lens[s] = raw[s]
        acc += raw[s]
        hcu[s + 1] = acc
    T = Int(acc)
    var n = T * d
    var hq = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        if kind == 1:
            hq[i] = 0.0
            hk[i] = 0.0
            hv[i] = 0.0
        elif kind == 2:
            hq[i] = -Float32((rng_state >> 33) % 2000) / 1000.0 + 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hk[i] = -Float32((rng_state >> 33) % 2000) / 1000.0 + 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hv[i] = -Float32((rng_state >> 33) % 2000) / 1000.0 + 1.0
        else:
            hq[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hk[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hv[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](n)
    ctx.synchronize()
    var scale = 1.0 / sqrt(Float64(d))
    for s in range(S):
        var st = Int(hcu[s])
        var en = Int(hcu[s + 1])
        for i in range(st, en):
            var nkeys = i - st + 1
            var m: Float64 = -1e30
            for j in range(nkeys):
                var acc2: Float64 = 0.0
                for e in range(d):
                    acc2 += Float64(hq[i * d + e]) * Float64(
                        hk[(st + j) * d + e])
                var sc = acc2 * scale
                if sc > m:
                    m = sc
            var z: Float64 = 0.0
            for j in range(nkeys):
                var acc2: Float64 = 0.0
                for e in range(d):
                    acc2 += Float64(hq[i * d + e]) * Float64(
                        hk[(st + j) * d + e])
                z += exp(acc2 * scale - m)
            for e in range(d):
                var acc2: Float64 = 0.0
                for j in range(nkeys):
                    var acc3: Float64 = 0.0
                    for ee in range(d):
                        acc3 += Float64(hq[i * d + ee]) * Float64(
                            hk[(st + j) * d + ee])
                    acc2 += exp(acc3 * scale - m) * Float64(
                        hv[(st + j) * d + e])
                href[i * d + e] = acc2 / z
    var dq = ctx.enqueue_create_buffer[DType.float32](n)
    var dk = ctx.enqueue_create_buffer[DType.float32](n)
    var dv = ctx.enqueue_create_buffer[DType.float32](n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](n)
    var dcu = ctx.enqueue_create_buffer[DType.int32](S + 1)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.enqueue_copy(dst_buf=dcu, src_buf=hcu)
    ctx.synchronize()
    ctx.enqueue_function[attn_kernel](dq, dk, dv, dcu, do_, Int32(d),
        grid_dim=T, block_dim=1)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(n):
        var got = Float64(ho[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-4 + 1e-4 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case T=", T, " d=", d, " S=", S, " kind=", kind,
          " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    # (o0..o9 lengths, mtotal, G->S, d, kind) — lengths list per case
    if not run_case(ctx, 0x1111111, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 4, 0):
        print("FAILED")
        return
    if not run_case(ctx, 0x2222222, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 16, 0):
        print("FAILED")
        return
    if not run_case(ctx, 0x3333333, 3, 5, 2, 4, 0, 0, 0, 0, 0, 0, 4, 16, 0):
        print("FAILED")
        return
    if not run_case(ctx, 0x4444444, 7, 13, 5, 30, 11, 0, 0, 0, 0, 0, 5, 64, 0):
        print("FAILED")
        return
    if not run_case(ctx, 0x5555555, 6, 10, 4, 0, 0, 0, 0, 0, 0, 0, 3, 16, 1):
        print("FAILED")
        return
    if not run_case(ctx, 0x6666666, 12, 20, 0, 0, 0, 0, 0, 0, 0, 0, 2, 32, 2):
        print("FAILED")
        return
    if not run_case(ctx, 0x7777777, 2, 2, 2, 2, 2, 2, 2, 2, 200, 0, 9, 64, 0):
        print("FAILED")
        return
    print("varlen-causal-attention mojo: all ok")
