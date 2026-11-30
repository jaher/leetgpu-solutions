# Fused RoPE Causal Attention (LeetGPU #153, hard) — Modular Mojo GPU
# kernel on the GB10. Causal GQA with rotate-half RoPE fused: thread
# per (head h, query i, feature d) with deterministic redundancy —
# every thread recomputes ALL scores (full-D dot over e = 0..D-1,
# rotating q[e] with table row i and k[e] with row j per term), two
# fp64 passes over the causal prefix (max, then z + this thread's V
# lane); values NOT rotated; inputs untouched. fp32 I/O, fp64
# accumulation. Mojo 1.2.0, max.gpu.
from std.math import cos, exp, pow, sin, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def rope_ca_kernel(q: Pointer[Float32, MutAnyOrigin],
                   k: Pointer[Float32, MutAnyOrigin],
                   v: Pointer[Float32, MutAnyOrigin],
                   c: Pointer[Float32, MutAnyOrigin],
                   s: Pointer[Float32, MutAnyOrigin],
                   o: Pointer[Float32, MutAnyOrigin],
                   Hq: Int32, Hkv: Int32, S: Int32, D: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(S) * Int(Hq) * Int(D):
        var d = t % Int(D)
        var h = (t // Int(D)) % Int(Hq)
        var i = t // (Int(D) * Int(Hq))
        var g = h // (Int(Hq) // Int(Hkv))
        var scale = 1.0 / sqrt(Float64(D))
        var half = Int(D) // 2
        var qbase = (h * Int(S) + i) * Int(D)
        # pass 1: max over the causal prefix (full-D score dot, both
        # vectors rotated per position on the fly)
        var mx: Float64 = -1e30
        var j: Int = 0
        while j <= i:
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < Int(D):
                var f = e % half
                var pd = (e + half) % Int(D)
                var ce = Float64(c.unsafe_offset(i * half + f)[])
                var se = Float64(s.unsafe_offset(i * half + f)[])
                var cj = Float64(c.unsafe_offset(j * half + f)[])
                var sj = Float64(s.unsafe_offset(j * half + f)[])
                var sgn = -1.0 if e < half else 1.0
                var xq = Float64(q.unsafe_offset(qbase + e)[])
                var xqp = Float64(q.unsafe_offset(qbase + pd)[])
                var qr = xq * ce + xqp * se * sgn
                var kbase = (g * Int(S) + j) * Int(D)
                var xk = Float64(k.unsafe_offset(kbase + e)[])
                var xkp = Float64(k.unsafe_offset(kbase + pd)[])
                var kr = xk * cj + xkp * sj * sgn
                acc += qr * kr
                e += 1
            var sc = acc * scale
            if sc > mx:
                mx = sc
            j += 1
        # pass 2: z + this thread's V lane (every thread accumulates
        # its own z — scores are identical across lanes)
        var z: Float64 = 0.0
        var acc2: Float64 = 0.0
        j = 0
        while j <= i:
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < Int(D):
                var f = e % half
                var pd = (e + half) % Int(D)
                var ce = Float64(c.unsafe_offset(i * half + f)[])
                var se = Float64(s.unsafe_offset(i * half + f)[])
                var cj = Float64(c.unsafe_offset(j * half + f)[])
                var sj = Float64(s.unsafe_offset(j * half + f)[])
                var sgn = -1.0 if e < half else 1.0
                var xq = Float64(q.unsafe_offset(qbase + e)[])
                var xqp = Float64(q.unsafe_offset(qbase + pd)[])
                var qr = xq * ce + xqp * se * sgn
                var kbase = (g * Int(S) + j) * Int(D)
                var xk = Float64(k.unsafe_offset(kbase + e)[])
                var xkp = Float64(k.unsafe_offset(kbase + pd)[])
                var kr = xk * cj + xkp * sj * sgn
                acc += qr * kr
                e += 1
            var w = exp(acc * scale - mx)
            z += w
            acc2 += w * Float64(v.unsafe_offset(
                (g * Int(S) + j) * Int(D) + d)[])
            j += 1
        o.unsafe_offset((h * Int(S) + i) * Int(D) + d)[] = \
            Float32(acc2 / z)


def run_case[HQ: Int, HKV: Int, S: Int, D: Int](ctx: DeviceContext,
                                                seed: UInt64, kind: Int,
                                                base: Float64) raises -> Bool:
    # kind 0: statement example; 1: geometric tables (base); 2:
    # arbitrary angles
    comptime hq = HQ
    comptime hkv = HKV
    comptime s_n = S
    comptime d_n = D
    var half = d_n // 2
    var hq_b = ctx.enqueue_create_host_buffer[DType.float32](
        hq * s_n * d_n)
    var hk_b = ctx.enqueue_create_host_buffer[DType.float32](
        hkv * s_n * d_n)
    var hv_b = ctx.enqueue_create_host_buffer[DType.float32](
        hkv * s_n * d_n)
    var hc = ctx.enqueue_create_host_buffer[DType.float32](s_n * half)
    var hs = ctx.enqueue_create_host_buffer[DType.float32](s_n * half)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](
        hq * s_n * d_n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        var qv = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0,
                  1.0, 0.0, 0.0, 1.0]
        var vv = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                  0.0, 0.0, 1.0, 0.0]
        var cv = [1.0, 1.0, 0.0, 1.0, -1.0, 1.0]
        var sv = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        for x in range(hq * s_n * d_n):
            hq_b[x] = Float32(qv[x])
            hv_b[x] = Float32(vv[x])
        for x in range(hkv * s_n * d_n):
            hk_b[x] = Float32(qv[x])
        for x in range(s_n * half):
            hc[x] = Float32(cv[x])
            hs[x] = Float32(sv[x])
    elif kind == 2:
        for x in range(hq * s_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hq_b[x] = Float32((rng_state >> 33) % 6000) / 1000.0 - 3.0
        for x in range(hkv * s_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hk_b[x] = Float32((rng_state >> 33) % 6000) / 1000.0 - 3.0
        for x in range(hkv * s_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hv_b[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for x in range(s_n * half):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var ang = (Float64(rng_state >> 33) % 2000000.0) / 1000000.0 * \
                3.141592653589793 - 3.141592653589793
            hc[x] = Float32(cos(ang))
            hs[x] = Float32(sin(ang))
    else:
        for x in range(hq * s_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hq_b[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for x in range(hkv * s_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hk_b[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for x in range(hkv * s_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hv_b[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for p in range(s_n):
            for f in range(half):
                var theta = Float64(p) * \
                    pow(base, -2.0 * Float64(f) / Float64(d_n))
                hc[p * half + f] = Float32(cos(theta))
                hs[p * half + f] = Float32(sin(theta))
    # fp64 host reference (rotate-half, causal prefix softmax)
    var href = ctx.enqueue_create_host_buffer[DType.float64](
        hq * s_n * d_n)
    ctx.synchronize()
    var scale = 1.0 / sqrt(Float64(d_n))
    for h in range(hq):
        var g = h // (hq // hkv)
        for i in range(s_n):
            var mx: Float64 = -1e30
            var sc = ctx.enqueue_create_host_buffer[DType.float64](i + 1)
            ctx.synchronize()
            for j in range(i + 1):
                var acc: Float64 = 0.0
                for f in range(half):
                    var ci = Float64(hc[i * half + f])
                    var si = Float64(hs[i * half + f])
                    var cj = Float64(hc[j * half + f])
                    var sj = Float64(hs[j * half + f])
                    var q0 = Float64(hq_b[(h * s_n + i) * d_n + f])
                    var q1 = Float64(hq_b[(h * s_n + i) * d_n + f + half])
                    var k0 = Float64(hk_b[(g * s_n + j) * d_n + f])
                    var k1 = Float64(hk_b[(g * s_n + j) * d_n + f + half])
                    var qr0 = q0 * ci - q1 * si
                    var qr1 = q1 * ci + q0 * si
                    var kr0 = k0 * cj - k1 * sj
                    var kr1 = k1 * cj + k0 * sj
                    acc += qr0 * kr0 + qr1 * kr1
                sc[j] = acc * scale
                if sc[j] > mx:
                    mx = sc[j]
            var z: Float64 = 0.0
            for j in range(i + 1):
                sc[j] = exp(sc[j] - mx)
                z += sc[j]
            for e in range(d_n):
                var a: Float64 = 0.0
                for j in range(i + 1):
                    a += sc[j] * Float64(hv_b[(g * s_n + j) * d_n + e])
                href[(h * s_n + i) * d_n + e] = a / z
    # device path
    var dq = ctx.enqueue_create_buffer[DType.float32](hq * s_n * d_n)
    var dk = ctx.enqueue_create_buffer[DType.float32](hkv * s_n * d_n)
    var dv = ctx.enqueue_create_buffer[DType.float32](hkv * s_n * d_n)
    var dc = ctx.enqueue_create_buffer[DType.float32](s_n * half)
    var ds = ctx.enqueue_create_buffer[DType.float32](s_n * half)
    var do_ = ctx.enqueue_create_buffer[DType.float32](hq * s_n * d_n)
    var hz = ctx.enqueue_create_host_buffer[DType.float32](hq * s_n * d_n)
    ctx.synchronize()
    for x in range(hq * s_n * d_n):
        hz[x] = 0.0
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq_b)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk_b)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv_b)
    ctx.enqueue_copy(dst_buf=dc, src_buf=hc)
    ctx.enqueue_copy(dst_buf=ds, src_buf=hs)
    ctx.enqueue_copy(dst_buf=do_, src_buf=hz)
    ctx.synchronize()
    var tot = s_n * hq * d_n
    ctx.enqueue_function[rope_ca_kernel](dq, dk, dv, dc, ds, do_,
        Int32(hq), Int32(hkv), Int32(s_n), Int32(d_n),
        grid_dim=(tot + 255) // 256, block_dim=256)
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
    print("case Hq=", hq, " Hkv=", hkv, " S=", s_n, " d=", d_n,
        " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    # statement example
    if not run_case[1, 1, 3, 4](ctx, 0, 0, 10000.0):
        print("FAILED")
        return
    # single token
    if not run_case[2, 1, 1, 4](ctx, 0x153153153, 1, 10000.0):
        print("FAILED")
        return
    # S=7 non-pow2
    if not run_case[1, 1, 7, 4](ctx, 0x253253253, 1, 10000.0):
        print("FAILED")
        return
    # GQA 2/2
    if not run_case[2, 2, 32, 16](ctx, 0x353353353, 1, 10000.0):
        print("FAILED")
        return
    # arbitrary angles
    if not run_case[2, 1, 64, 32](ctx, 0x453453453, 2, 10000.0):
        print("FAILED")
        return
    # GQA 8/2
    if not run_case[8, 2, 64, 16](ctx, 0x553553553, 1, 10000.0):
        print("FAILED")
        return
    # d=34 non-pow2
    if not run_case[4, 4, 255, 34](ctx, 0x653653653, 1, 10000.0):
        print("FAILED")
        return
    # base 500k
    if not run_case[8, 1, 256, 128](ctx, 0x753753753, 1, 500000.0):
        print("FAILED")
        return
    # moderate perf-like
    if not run_case[16, 4, 1024, 64](ctx, 0x853853853, 1, 10000.0):
        print("FAILED")
        return
    print("fused-rope-causal-attention mojo: all ok")
