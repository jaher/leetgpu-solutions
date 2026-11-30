# Causal self-attention (LeetGPU #53, hard) — Modular Mojo GPU kernel
# on the GB10. Single-head causal SDPA: one THREAD per query row,
# three-pass attention over keys 0..i only (rowmax pass, denominator
# pass in its OWN pass — the #80 lesson, output pass with scores
# recomputed). The causal bound is the row index itself — late rows
# do more work (the natural triangular load). fp64 accumulation;
# fp32 I/O. Mojo 1.2.0, max.gpu.
from std.math import exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def attn_kernel(q: Pointer[Float32, MutAnyOrigin],
                k: Pointer[Float32, MutAnyOrigin],
                v: Pointer[Float32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                M: Int32, d: Int32, scale: Float32):
    var m = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if m < Int(M):
        var nkeys = m + 1                    # causal: keys 0..m
        # pass 1: row max
        var mx: Float64 = -1e30
        var j: Int = 0
        while j < nkeys:
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < Int(d):
                acc += Float64(q.unsafe_offset(m * Int(d) + e)[]) * Float64(
                    k.unsafe_offset(j * Int(d) + e)[])
                e += 1
            var sc = acc * Float64(scale)
            if sc > mx:
                mx = sc
            j += 1
        # pass 2: denominator
        var dsum: Float64 = 0.0
        j = 0
        while j < nkeys:
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < Int(d):
                acc += Float64(q.unsafe_offset(m * Int(d) + e)[]) * Float64(
                    k.unsafe_offset(j * Int(d) + e)[])
                e += 1
            dsum += exp(acc * Float64(scale) - mx)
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
                    acc2 += Float64(q.unsafe_offset(m * Int(d) + ee)[]) * Float64(
                        k.unsafe_offset(j * Int(d) + ee)[])
                    ee += 1
                acc += exp(acc2 * Float64(scale) - mx) * Float64(
                    v.unsafe_offset(j * Int(d) + e)[])
                j += 1
            o.unsafe_offset(m * Int(d) + e)[] = Float32(acc / dsum)
            e += 1


def run_case[M: Int](ctx: DeviceContext, seed: UInt64, d: Int,
        kind: Int) raises -> Bool:
    # kind 0: statement example (M=2); 1: LCG random
    comptime m = M
    var hq = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    ctx.synchronize()
    if kind == 0 and m == 2:
        hq[0] = 1.0
        hq[1] = 0.0
        hq[2] = 0.0
        hq[3] = 0.0
        hq[4] = 0.0
        hq[5] = 1.0
        hq[6] = 0.0
        hq[7] = 0.0
        hk[0] = 1.0
        hk[1] = 0.0
        hk[2] = 0.0
        hk[3] = 0.0
        hk[4] = 0.0
        hk[5] = 1.0
        hk[6] = 0.0
        hk[7] = 0.0
        hv[0] = 1.0
        hv[1] = 2.0
        hv[2] = 3.0
        hv[3] = 4.0
        hv[4] = 5.0
        hv[5] = 6.0
        hv[6] = 7.0
        hv[7] = 8.0
    else:
        var rng_state: UInt64 = seed
        for i in range(m * d):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hq[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hk[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hv[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference (causal rows)
    var href = ctx.enqueue_create_host_buffer[DType.float64](m * d)
    ctx.synchronize()
    var scale = 1.0 / sqrt(Float64(d))
    for i in range(m):
        var nkeys = i + 1
        var mx: Float64 = -1e30
        for j in range(nkeys):
            var acc: Float64 = 0.0
            for e in range(d):
                acc += Float64(hq[i * d + e]) * Float64(hk[j * d + e])
            var sc = acc * scale
            if sc > mx:
                mx = sc
        var z: Float64 = 0.0
        for j in range(nkeys):
            var acc: Float64 = 0.0
            for e in range(d):
                acc += Float64(hq[i * d + e]) * Float64(hk[j * d + e])
            z += exp(acc * scale - mx)
        for e in range(d):
            var acc2: Float64 = 0.0
            for j in range(nkeys):
                var acc3: Float64 = 0.0
                for ee in range(d):
                    acc3 += Float64(hq[i * d + ee]) * Float64(hk[j * d + ee])
                acc2 += exp(acc3 * scale - mx) * Float64(hv[j * d + e])
            href[i * d + e] = acc2 / z
    var dq = ctx.enqueue_create_buffer[DType.float32](m * d)
    var dk = ctx.enqueue_create_buffer[DType.float32](m * d)
    var dv = ctx.enqueue_create_buffer[DType.float32](m * d)
    var do_ = ctx.enqueue_create_buffer[DType.float32](m * d)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.synchronize()
    ctx.enqueue_function[attn_kernel](dq, dk, dv, do_, Int32(m), Int32(d),
        Float32(scale), grid_dim=(m + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(m * d):
        var got = Float64(ho[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 2e-3 + 2e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case M=", m, " d=", d, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2](ctx, 0, 4, 0):
        print("FAILED")
        return
    if not run_case[1](ctx, 0x1111111, 8, 1):
        print("FAILED")
        return
    if not run_case[5](ctx, 0x2222222, 16, 1):
        print("FAILED")
        return
    if not run_case[16](ctx, 0x3333333, 128, 1):
        print("FAILED")
        return
    if not run_case[64](ctx, 0x4444444, 64, 1):
        print("FAILED")
        return
    print("causal-attention mojo: all ok")
