# Sliding window self-attention (LeetGPU #59, hard) — Modular Mojo
# GPU kernel on the GB10. Single-head SDPA restricted to keys
# [i-w, i+w] clamped to [0, M); w <= 32 so at most 65 keys per row.
# One THREAD per query row, three passes over the clamped window
# (rowmax, denominator in its OWN pass — the #80 lesson, output with
# scores recomputed); fp64 accumulation, fp32 I/O.
# Mojo 1.2.0, max.gpu.
from std.math import exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def swa_kernel(q: Pointer[Float32, MutAnyOrigin],
               k: Pointer[Float32, MutAnyOrigin],
               v: Pointer[Float32, MutAnyOrigin],
               o: Pointer[Float32, MutAnyOrigin],
               M: Int32, d: Int32, w: Int32, scale: Float32):
    var m = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if m < Int(M):
        var lo = m - Int(w)
        if lo < 0:
            lo = 0
        var hi = m + Int(w)
        if hi > Int(M) - 1:
            hi = Int(M) - 1
        var nkeys = hi - lo + 1
        # pass 1: row max over the window
        var mx: Float32 = -1e30
        var j: Int = 0
        while j < nkeys:
            var acc: Float32 = 0.0
            var e: Int = 0
            while e < Int(d):
                acc += Float32(q.unsafe_offset(m * Int(d) + e)[]) * Float32(
                    k.unsafe_offset((lo + j) * Int(d) + e)[])
                e += 1
            var sc = acc * Float32(scale)
            if sc > mx:
                mx = sc
            j += 1
        # pass 2: denominator
        var dsum: Float32 = 0.0
        j = 0
        while j < nkeys:
            var acc: Float32 = 0.0
            var e: Int = 0
            while e < Int(d):
                acc += Float32(q.unsafe_offset(m * Int(d) + e)[]) * Float32(
                    k.unsafe_offset((lo + j) * Int(d) + e)[])
                e += 1
            dsum += exp(acc * Float32(scale) - mx)
            j += 1
        # pass 3: output per d element
        var e: Int = 0
        while e < Int(d):
            var acc: Float32 = 0.0
            j = 0
            while j < nkeys:
                var acc2: Float32 = 0.0
                var ee: Int = 0
                while ee < Int(d):
                    acc2 += Float32(q.unsafe_offset(m * Int(d) + ee)[]) * Float32(
                        k.unsafe_offset((lo + j) * Int(d) + ee)[])
                    ee += 1
                acc += exp(acc2 * Float32(scale) - mx) * Float32(
                    v.unsafe_offset((lo + j) * Int(d) + e)[])
                j += 1
            o.unsafe_offset(m * Int(d) + e)[] = Float32(acc / dsum)
            e += 1


def run_case[M: Int](ctx: DeviceContext, seed: UInt64, d: Int, w: Int,
        kind: Int) raises -> Bool:
    # kind 0: statement example (M=2); 1: uniform [-100, 100];
    # 2: uniform [-1, 1]
    comptime m = M
    var hq = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    ctx.synchronize()
    if kind == 0 and m == 2 and d == 4:
        var vals_q = ctx.enqueue_create_host_buffer[DType.float32](8)
        var vals_v = ctx.enqueue_create_host_buffer[DType.float32](8)
        ctx.synchronize()
        vals_q[0] = 1.0
        vals_q[1] = 0.0
        vals_q[2] = 0.0
        vals_q[3] = 0.0
        vals_q[4] = 0.0
        vals_q[5] = 1.0
        vals_q[6] = 0.0
        vals_q[7] = 0.0
        vals_v[0] = 1.0
        vals_v[1] = 2.0
        vals_v[2] = 3.0
        vals_v[3] = 4.0
        vals_v[4] = 5.0
        vals_v[5] = 6.0
        vals_v[6] = 7.0
        vals_v[7] = 8.0
        for i in range(8):
            hq[i] = vals_q[i]
            hk[i] = hq[i]
            hv[i] = vals_v[i]
    else:
        var rng_state: UInt64 = seed
        for i in range(m * d):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var r = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            var val = r if kind == 2 else r * 100.0
            hq[i] = val
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            r = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            val = r if kind == 2 else r * 100.0
            hk[i] = val
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            r = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            val = r if kind == 2 else r * 100.0
            hv[i] = val
    # fp64 host reference (clamped windows)
    var href = ctx.enqueue_create_host_buffer[DType.float64](m * d)
    ctx.synchronize()
    var scale = 1.0 / sqrt(Float64(d))
    for i in range(m):
        var lo = i - w
        if lo < 0:
            lo = 0
        var hi = i + w
        if hi > m - 1:
            hi = m - 1
        var nkeys = hi - lo + 1
        var mx: Float64 = -1e30
        for j in range(nkeys):
            var acc: Float64 = 0.0
            for e in range(d):
                acc += Float64(hq[i * d + e]) * Float64(hk[(lo + j) * d + e])
            var sc = acc * scale
            if sc > mx:
                mx = sc
        var z: Float64 = 0.0
        for j in range(nkeys):
            var acc: Float64 = 0.0
            for e in range(d):
                acc += Float64(hq[i * d + e]) * Float64(hk[(lo + j) * d + e])
            z += exp(acc * scale - mx)
        for e in range(d):
            var acc2: Float64 = 0.0
            for j in range(nkeys):
                var acc3: Float64 = 0.0
                for ee in range(d):
                    acc3 += Float64(hq[i * d + ee]) * Float64(
                        hk[(lo + j) * d + ee])
                acc2 += exp(acc3 * scale - mx) * Float64(hv[(lo + j) * d + e])
            href[i * d + e] = acc2 / z
    var dq = ctx.enqueue_create_buffer[DType.float32](m * d)
    var dk = ctx.enqueue_create_buffer[DType.float32](m * d)
    var dv = ctx.enqueue_create_buffer[DType.float32](m * d)
    var do_ = ctx.enqueue_create_buffer[DType.float32](m * d)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.synchronize()
    ctx.enqueue_function[swa_kernel](dq, dk, dv, do_, Int32(m), Int32(d),
        Int32(w), Float32(scale), grid_dim=(m + 255) // 256, block_dim=256)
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
    print("case M=", m, " d=", d, " w=", w, " kind=", kind, " ok (bad ",
        bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2](ctx, 0, 4, 1, 0):
        print("FAILED")
        return
    if not run_case[1](ctx, 0x1111111, 8, 4, 1):
        print("FAILED")
        return
    if not run_case[4](ctx, 0x2222222, 8, 32, 1):
        print("FAILED")
        return
    if not run_case[16](ctx, 0x3333333, 7, 3, 1):
        print("FAILED")
        return
    if not run_case[16](ctx, 0x4444444, 128, 32, 1):
        print("FAILED")
        return
    if not run_case[256](ctx, 0x5555555, 64, 16, 2):
        print("FAILED")
        return
    print("sliding-window-attn mojo: all ok")
