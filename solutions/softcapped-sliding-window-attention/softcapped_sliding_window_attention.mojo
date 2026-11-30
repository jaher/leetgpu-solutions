# Softcapped Sliding Window Attention (LeetGPU #152, hard) — Modular
# Mojo GPU kernel on the GB10. Gemma-2 local attention: query i of
# head h (KV head g = h // (Hq/Hkv)) attends to j in
# [max(0, i-w+1), i]; every score squashed s = cap * tanh(sc / cap)
# (tanh via 2/(1+exp(-2x)) - 1 — fp64 exp is available, tl-style tanh
# isn't); two fp64 passes over the window (max, then z +
# V-accumulator). fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from std.math import exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def swa_kernel(q: Pointer[Float32, MutAnyOrigin],
               k: Pointer[Float32, MutAnyOrigin],
               v: Pointer[Float32, MutAnyOrigin],
               o: Pointer[Float32, MutAnyOrigin],
               Hq: Int32, Hkv: Int32, S: Int32, D: Int32, W: Int32,
               cap: Float64):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var h = Int(block_idx.y)
    if i < Int(S):
        var g = h // (Int(Hq) // Int(Hkv))
        var scale = 1.0 / sqrt(Float64(D))
        var qbase = (h * Int(S) + i) * Int(D)
        var lo = i - Int(W) + 1
        if lo < 0:
            lo = 0
        # pass 1: max over the window
        var mx: Float64 = -1e30
        var j: Int = lo
        while j <= i:
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < Int(D):
                acc += Float64(q.unsafe_offset(qbase + e)[]) * \
                    Float64(k.unsafe_offset(
                        (g * Int(S) + j) * Int(D) + e)[])
                e += 1
            var sc = acc * scale
            var s = cap * (2.0 / (1.0 + exp(-2.0 * sc / cap)) - 1.0)
            if s > mx:
                mx = s
            j += 1
        # pass 2: z + V-accumulator (z accumulates ONCE per window
        # element — the per-feature loop is inside the j loop)
        var z: Float64 = 0.0
        var e: Int = 0
        while e < Int(D):
            var acc2: Float64 = 0.0
            j = lo
            while j <= i:
                var acc: Float64 = 0.0
                var e2: Int = 0
                while e2 < Int(D):
                    acc += Float64(q.unsafe_offset(qbase + e2)[]) * \
                        Float64(k.unsafe_offset(
                            (g * Int(S) + j) * Int(D) + e2)[])
                    e2 += 1
                var sc = acc * scale
                var s = cap * (2.0 / (1.0 + exp(-2.0 * sc / cap)) - 1.0)
                var w = exp(s - mx)
                acc2 += w * Float64(v.unsafe_offset(
                    (g * Int(S) + j) * Int(D) + e)[])
                if e == 0:
                    z += w
                j += 1
            o.unsafe_offset(qbase + e)[] = Float32(acc2 / z)
            e += 1


def run_case[HQ: Int, HKV: Int, S: Int, D: Int](
        ctx: DeviceContext, seed: UInt64, kind: Int, W: Int,
        cap: Float64) raises -> Bool:
    # kind 0: statement example (S=3 d=2 w=2 cap=1); 1: random
    comptime hq = HQ
    comptime hkv = HKV
    comptime s_n = S
    comptime d_n = D
    var hq_buf = ctx.enqueue_create_host_buffer[DType.float32](
        hq * s_n * d_n)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](
        hkv * s_n * d_n)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](
        hkv * s_n * d_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](
        hq * s_n * d_n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        # statement example: Hq=2 Hkv=1 S=3 d=2 w=2 cap=1
        var qv = [2.0, 0.0, 0.0, 2.0, 2.0, 2.0,
                  -2.0, 0.0, 0.0, -2.0, 2.0, -2.0]
        var kv = [1.0, 0.0, 0.0, 1.0, 1.0, -1.0]
        var vv = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        for x in range(12):
            hq_buf[x] = Float32(qv[x])
        for x in range(6):
            hk[x] = Float32(kv[x])
            hv[x] = Float32(vv[x])
    else:
        for x in range(hq * s_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hq_buf[x] = Float32((rng_state >> 33) % 2000) / 500.0 - 2.0
        for x in range(hkv * s_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hk[x] = Float32((rng_state >> 33) % 2000) / 500.0 - 2.0
        for x in range(hkv * s_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hv[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](
        hq * s_n * d_n)
    ctx.synchronize()
    var scale = 1.0 / sqrt(Float64(d_n))
    for h in range(hq):
        var g = h // (hq // hkv)
        for i in range(s_n):
            var lo = i - W + 1
            if lo < 0:
                lo = 0
            var mx: Float64 = -1e30
            var sc = ctx.enqueue_create_host_buffer[DType.float64](
                i - lo + 1)
            ctx.synchronize()
            for j in range(lo, i + 1):
                var acc: Float64 = 0.0
                for e in range(d_n):
                    acc += Float64(hq_buf[(h * s_n + i) * d_n + e]) * \
                        Float64(hk[(g * s_n + j) * d_n + e])
                var sv = cap * (2.0 / (1.0 + exp(-2.0 * acc * scale / cap)) - 1.0)
                sc[j - lo] = sv
                if sv > mx:
                    mx = sv
            var z: Float64 = 0.0
            for j in range(i - lo + 1):
                sc[j] = exp(sc[j] - mx)
                z += sc[j]
            for e in range(d_n):
                var acc: Float64 = 0.0
                for j in range(i - lo + 1):
                    acc += sc[j] * Float64(hv[(g * s_n + lo + j) * d_n + e])
                href[(h * s_n + i) * d_n + e] = acc / z
    # device path
    var dq = ctx.enqueue_create_buffer[DType.float32](hq * s_n * d_n)
    var dk = ctx.enqueue_create_buffer[DType.float32](hkv * s_n * d_n)
    var dv = ctx.enqueue_create_buffer[DType.float32](hkv * s_n * d_n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](hq * s_n * d_n)
    var hz = ctx.enqueue_create_host_buffer[DType.float32](hq * s_n * d_n)
    ctx.synchronize()
    for x in range(hq * s_n * d_n):
        hz[x] = 0.0
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq_buf)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.enqueue_copy(dst_buf=do_, src_buf=hz)
    ctx.synchronize()
    ctx.enqueue_function[swa_kernel](dq, dk, dv, do_, Int32(hq),
        Int32(hkv), Int32(s_n), Int32(d_n), Int32(W), Float64(cap),
        grid_dim=((s_n + 255) // 256, hq), block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for x in range(hq * s_n * d_n):
        var got = Float64(ho[x])
        var want = href[x]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-5 + 1e-5 * awant:
            bad += 1
            if bad <= 3:
                print("  [", x, "] got ", got, " want ", want)
    print("case Hq=", hq, " Hkv=", hkv, " S=", s_n, " d=", d_n, " w=",
        W, " cap=", cap, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    # statement example
    if not run_case[2, 1, 3, 2](ctx, 0, 0, 2, 1.0):
        print("FAILED")
        return
    # single token w=1
    if not run_case[2, 1, 1, 4](ctx, 0x152152152, 1, 1, 5.0):
        print("FAILED")
        return
    # w=1 inclusive-window trap
    if not run_case[4, 2, 5, 8](ctx, 0x252252252, 1, 1, 10.0):
        print("FAILED")
        return
    # w=3, cap=30
    if not run_case[2, 1, 9, 4](ctx, 0x352352352, 1, 3, 30.0):
        print("FAILED")
        return
    # w=4, cap=50
    if not run_case[2, 2, 12, 8](ctx, 0x452452452, 1, 4, 50.0):
        print("FAILED")
        return
    # window >= seq_len: plain causal
    if not run_case[2, 2, 32, 16](ctx, 0x552552552, 1, 100, 20.0):
        print("FAILED")
        return
    # small cap saturation
    if not run_case[2, 1, 64, 32](ctx, 0x652652652, 1, 20, 2.0):
        print("FAILED")
        return
    # GQA mapping
    if not run_case[8, 2, 64, 16](ctx, 0x752752752, 1, 16, 10.0):
        print("FAILED")
        return
    # non-pow2 S, w=37
    if not run_case[4, 4, 255, 32](ctx, 0x852852852, 1, 37, 15.0):
        print("FAILED")
        return
    # MQA tile tails
    if not run_case[4, 1, 333, 64](ctx, 0x952952952, 1, 100, 10.0):
        print("FAILED")
        return
    # moderate perf-like
    if not run_case[16, 4, 512, 64](ctx, 0xa52a52a52, 1, 128, 10.0):
        print("FAILED")
        return
    print("softcapped-sliding-window-attention mojo: all ok")
