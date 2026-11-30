# Multi-Head Attention (LeetGPU #12) — Modular Mojo GPU kernel on the
# GB10. Two-pass attention per (head, query token): one THREAD per
# (head, query row) — rowmax over the head's N keys (column slice
# [off, off+dk) of the row-major (N, dm) tensors), then denominator +
# output pass per dk element (scores recomputed; the GQA #80
# dsum-scope discipline). fp64 accumulation; heads independent (one
# owner per output element). Self-checks the statement examples plus
# random shapes. Mojo 1.2.0, max.gpu.
from std.math import ceildiv, exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def mha_kernel(q: Pointer[Float32, MutAnyOrigin],
               k: Pointer[Float32, MutAnyOrigin],
               v: Pointer[Float32, MutAnyOrigin],
               o: Pointer[Float32, MutAnyOrigin],
               N: Int32, dm: Int32, dk: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var head = t // Int(N)
    var i = t % Int(N)
    var H = Int(dm) // Int(dk)
    if head < H:
        var off = head * Int(dk)
        var scale = 1.0 / sqrt(Float64(dk))
        var qbase = i * Int(dm) + off
        var kbase = off
        var nkeys = Int(N)
        # pass 1: row max over the head's keys
        var m: Float64 = -1e30
        var j: Int = 0
        while j < nkeys:
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < Int(dk):
                acc += Float64(q.unsafe_offset(qbase + e)[]) * Float64(
                    k.unsafe_offset((j * Int(dm) + off) + e)[])
                e += 1
            var sc = acc * scale
            if sc > m:
                m = sc
            j += 1
        # pass 2: denominator (own pass)
        var dsum: Float64 = 0.0
        j = 0
        while j < nkeys:
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < Int(dk):
                acc += Float64(q.unsafe_offset(qbase + e)[]) * Float64(
                    k.unsafe_offset((j * Int(dm) + off) + e)[])
                e += 1
            dsum += exp(acc * scale - m)
            j += 1
        # pass 3: output per dk element
        var e: Int = 0
        while e < Int(dk):
            var acc: Float64 = 0.0
            j = 0
            while j < nkeys:
                var acc2: Float64 = 0.0
                var ee: Int = 0
                while ee < Int(dk):
                    acc2 += Float64(q.unsafe_offset(qbase + ee)[]) * Float64(
                        k.unsafe_offset((j * Int(dm) + off) + ee)[])
                    ee += 1
                acc += exp(acc2 * scale - m) * Float64(
                    v.unsafe_offset((j * Int(dm) + off) + e)[])
                j += 1
            o.unsafe_offset(i * Int(dm) + off + e)[] = Float32(acc / dsum)
            e += 1


def run_case[N: Int, dm: Int, h: Int](ctx: DeviceContext, seed: UInt64,
        mode: Int) raises -> Bool:
    comptime dk = dm // h
    comptime n = N * dm
    var hq = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    if mode == 0:
        # statement example 1 (N=2, dm=4, h=2)
        hq[0] = 1.0
        hq[1] = 0.0
        hq[2] = 2.0
        hq[3] = 3.0
        hq[4] = 4.0
        hq[5] = 5.0
        hq[6] = 6.0
        hq[7] = 7.0
        hk[0] = 1.0
        hk[1] = 2.0
        hk[2] = 3.0
        hk[3] = 4.0
        hk[4] = 5.0
        hk[5] = 6.0
        hk[6] = 7.0
        hk[7] = 8.0
        hv[0] = 0.5
        hv[1] = 1.0
        hv[2] = 1.5
        hv[3] = 2.0
        hv[4] = 2.5
        hv[5] = 3.0
        hv[6] = 3.5
        hv[7] = 4.0
    elif mode == 1:
        hq[0] = 1.0
        hq[1] = 1.0
        hk[0] = 2.0
        hk[1] = 0.0
        hv[0] = 3.0
        hv[1] = -1.0
    else:
        var rng_state: UInt64 = seed
        for i in range(n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hq[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hk[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hv[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference (per head, materialized row-serial)
    var href = ctx.enqueue_create_host_buffer[DType.float64](n)
    ctx.synchronize()
    var scale = 1.0 / sqrt(Float64(dk))
    for head in range(h):
        var off = head * dk
        for i in range(N):
            var m: Float64 = -1e30
            for j in range(N):
                var acc: Float64 = 0.0
                for c in range(dk):
                    acc += Float64(hq[i * dm + off + c]) * Float64(
                        hk[j * dm + off + c])
                var sc = acc * scale
                if sc > m:
                    m = sc
            var z: Float64 = 0.0
            for j in range(N):
                var acc: Float64 = 0.0
                for c in range(dk):
                    acc += Float64(hq[i * dm + off + c]) * Float64(
                        hk[j * dm + off + c])
                z += exp(acc * scale - m)
            for c in range(dk):
                var acc: Float64 = 0.0
                for j in range(N):
                    var acc2: Float64 = 0.0
                    for c2 in range(dk):
                        acc2 += Float64(hq[i * dm + off + c2]) * Float64(
                            hk[j * dm + off + c2])
                    acc += exp(acc2 * scale - m) * Float64(
                        hv[j * dm + off + c])
                href[i * dm + off + c] = acc / z
    var dq = ctx.enqueue_create_buffer[DType.float32](n)
    var dkv = ctx.enqueue_create_buffer[DType.float32](n)
    var dv = ctx.enqueue_create_buffer[DType.float32](n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dkv, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.synchronize()
    comptime threads = h * N
    comptime ntb = ceildiv(threads, 256)
    ctx.enqueue_function[mha_kernel](dq, dkv, dv, do_, Int32(N), Int32(dm),
        Int32(dk), grid_dim=ntb, block_dim=256)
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
    print("case N=", N, " dm=", dm, " h=", h, " mode=", mode,
          " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 4, 2](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[1, 2, 1](ctx, 0, 1):
        print("FAILED")
        return
    if not run_case[8, 6, 3](ctx, 0x1111111, 2):
        print("FAILED")
        return
    if not run_case[16, 64, 4](ctx, 0x2222222, 2):
        print("FAILED")
        return
    if not run_case[64, 256, 8](ctx, 0x3333333, 2):
        print("FAILED")
        return
    print("multi-head-attention mojo: all ok")
