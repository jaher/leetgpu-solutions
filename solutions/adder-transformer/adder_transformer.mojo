# Adder Transformer inference (LeetGPU #76) — Modular Mojo GPU kernel on
# the GB10. One thread per batch element; the autoregressive decode is a
# scalar fp64 loop inside the kernel (42 positions, single-head
# attention over a per-batch KV cache in global scratch). All math fp64
# (reference class; tolerance 2e-3). Batch axis = grid.x. Mojo 1.2.0,
# max.gpu.
from std.math import ceildiv, cos, exp, sin, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime om = 6.283185307179586 / 19.0


def decode_kernel(p: Pointer[Int32, MutAnyOrigin],
                  w: Pointer[Float32, MutAnyOrigin],
                  o: Pointer[Float32, MutAnyOrigin],
                  kc: Pointer[Float64, MutAnyOrigin],
                  vc: Pointer[Float64, MutAnyOrigin],
                  B: Int32):
    var b = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if b < Int(B):
        var w0 = Float64(w.unsafe_offset(0)[])
        var w1 = Float64(w.unsafe_offset(1)[])
        var q0 = Float64(w.unsafe_offset(2)[])
        var q1 = Float64(w.unsafe_offset(3)[])
        var v0 = Float64(w.unsafe_offset(4)[])
        var a = Float64(w.unsafe_offset(5)[])
        var c = Float64(w.unsafe_offset(6)[])
        var carry = Float64(w.unsafe_offset(7)[])
        var n0w = Float64(w.unsafe_offset(8)[])
        var n1w = Float64(w.unsafe_offset(9)[])
        comptime scale = 52.91764988494997
        var prev0: Float64 = 0.0
        var prev1: Float64 = 0.0
        for pos in range(42):
            var e0: Float64
            var e1: Float64
            if pos < 31:
                var d = Float64(p.unsafe_offset(b * 31 + pos)[])
                e0 = w0 - w1 * d * d
                e1 = -d
            else:
                var step = pos - 31
                var inv = 1.0 / sqrt(0.5 * (prev0 * prev0 + prev1 * prev1)
                                     + 1e-6)
                var o0 = prev0 * inv * n0w
                var o1 = prev1 * inv * n1w
                var best: Float64 = 0.0
                var bestv: Float64 = -1e300
                for dd in range(10):
                    var v = o0 * (w0 - w1 * Float64(dd) * Float64(dd)) \
                        + o1 * (-Float64(dd))
                    o.unsafe_offset((b * 11 + step) * 10 + dd)[] = Float32(v)
                    if v > bestv:
                        bestv = v
                        best = Float64(dd)
                e0 = w0 - w1 * best * best
                e1 = -best
            var inv = 1.0 / sqrt(0.5 * (e0 * e0 + e1 * e1) + 1e-6)
            var h0 = e0 * inv
            var h1 = e1 * inv
            var qr0 = h0 * q0
            var qr1 = h0 * q1
            var kr0 = h0
            var kr1: Float64 = 0.0
            var vr0 = h1 * v0
            var vr1: Float64 = 0.0
            var qi = 1.0 / sqrt(0.5 * (qr0 * qr0 + qr1 * qr1) + 1e-6)
            var ki = 1.0 / sqrt(0.5 * (kr0 * kr0 + kr1 * kr1) + 1e-6)
            var q0r = qr0 * qi
            var q1r = qr1 * qi
            var k0r = kr0 * ki
            var k1r = kr1 * ki
            var cs = Float64(cos(Float32(Float64(pos) * om)))
            var sn = Float64(sin(Float32(Float64(pos) * om)))
            var Q0 = q0r * cs - q1r * sn
            var Q1 = q0r * sn + q1r * cs
            var K0 = k0r * cs - k1r * sn
            var K1 = k0r * sn + k1r * cs
            kc.unsafe_offset((b * 42 + pos) * 2 + 0)[] = K0
            kc.unsafe_offset((b * 42 + pos) * 2 + 1)[] = K1
            vc.unsafe_offset((b * 42 + pos) * 2 + 0)[] = vr0
            vc.unsafe_offset((b * 42 + pos) * 2 + 1)[] = vr1
            var mx: Float64 = -1e300
            for t in range(pos + 1):
                var kt0 = kc.unsafe_offset((b * 42 + t) * 2 + 0)[]
                var kt1 = kc.unsafe_offset((b * 42 + t) * 2 + 1)[]
                var s = (Q0 * kt0 + Q1 * kt1) * scale
                if s > mx:
                    mx = s
            var denom: Float64 = 0.0
            var at0: Float64 = 0.0
            for t in range(pos + 1):
                var kt0 = kc.unsafe_offset((b * 42 + t) * 2 + 0)[]
                var kt1 = kc.unsafe_offset((b * 42 + t) * 2 + 1)[]
                var vt0 = vc.unsafe_offset((b * 42 + t) * 2 + 0)[]
                var e = exp((Q0 * kt0 + Q1 * kt1) * scale - mx)
                denom += e
                at0 += e * vt0
            at0 = at0 / denom
            var f0 = e0
            var f1 = e1 + at0
            var mn = 1.0 / sqrt(0.5 * (f0 * f0 + f1 * f1) + 1e-6)
            var mh0 = f0 * mn
            var mh1 = f1 * mn
            var g0 = mh0 * a + mh1 * c
            var g1 = mh0 * (a - c / 1000.0) + mh1 * c
            var mix0 = g0 / (1.0 + exp(-g0)) * mh0
            var mix1 = g1 / (1.0 + exp(-g1)) * mh0
            f1 = f1 + carry * (mix1 - mix0)
            prev0 = f0
            prev1 = f1


def run_case[B: Int](ctx: DeviceContext, seed: UInt64) raises -> Bool:
    comptime np_ = B * 31
    comptime no = B * 11 * 10
    var hp = ctx.enqueue_create_host_buffer[DType.int32](np_)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    # sparse digits like real prompts (40% fill)
    for i in range(np_):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        if Int((rng_state >> 33) % 100) < 40:
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hp[i] = Int32((rng_state >> 33) % 10)
        else:
            hp[i] = 0
    var hw = ctx.enqueue_create_host_buffer[DType.float32](10)
    ctx.synchronize()
    hw[0] = Float32(0.8)
    hw[1] = Float32(-0.05)
    hw[2] = Float32(1.2)
    hw[3] = Float32(0.7)
    hw[4] = Float32(1.5)
    hw[5] = Float32(0.9)
    hw[6] = Float32(0.3)
    hw[7] = Float32(2.0)
    hw[8] = Float32(1.0)
    hw[9] = Float32(1.0)
    var dp = ctx.enqueue_create_buffer[DType.int32](np_)
    var dw = ctx.enqueue_create_buffer[DType.float32](10)
    var dout = ctx.enqueue_create_buffer[DType.float32](no)
    var dkc = ctx.enqueue_create_buffer[DType.float64](B * 42 * 2)
    var dvc = ctx.enqueue_create_buffer[DType.float64](B * 42 * 2)
    ctx.enqueue_copy(dst_buf=dp, src_buf=hp)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.enqueue_function[decode_kernel](dp, dw, dout, dkc, dvc, Int32(B),
        grid_dim=ceildiv(B, 256), block_dim=256)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](no)
    ctx.enqueue_copy(dst_buf=ho, src_buf=dout)
    ctx.synchronize()
    # host reference (fp64, same equations)
    var w0 = Float64(hw[0])
    var w1 = Float64(hw[1])
    var q0 = Float64(hw[2])
    var q1 = Float64(hw[3])
    var v0 = Float64(hw[4])
    var a = Float64(hw[5])
    var c = Float64(hw[6])
    var carry = Float64(hw[7])
    var n0w = Float64(hw[8])
    var n1w = Float64(hw[9])
    comptime scale = 52.91764988494997
    var h = ctx.enqueue_create_host_buffer[DType.float64](B * 42 * 2)
    var Kc = ctx.enqueue_create_host_buffer[DType.float64](B * 42 * 2)
    var Vc = ctx.enqueue_create_host_buffer[DType.float64](B * 42 * 2)
    ctx.synchronize()
    for b in range(B):
        for pos in range(42):
            var e0: Float64
            var e1: Float64
            if pos < 31:
                var d = Float64(hp[b * 31 + pos])
                e0 = w0 - w1 * d * d
                e1 = -d
            else:
                var step = pos - 31
                var inv = 1.0 / sqrt(0.5 * (h[(b * 42 + pos - 1) * 2] *
                    h[(b * 42 + pos - 1) * 2] +
                    h[(b * 42 + pos - 1) * 2 + 1] *
                    h[(b * 42 + pos - 1) * 2 + 1]) + 1e-6)
                var o0 = h[(b * 42 + pos - 1) * 2] * inv * n0w
                var o1 = h[(b * 42 + pos - 1) * 2 + 1] * inv * n1w
                var best: Float64 = 0.0
                var bestv: Float64 = -1e300
                for dd in range(10):
                    var v = o0 * (w0 - w1 * Float64(dd) * Float64(dd)) \
                        + o1 * (-Float64(dd))
                    if v > bestv:
                        bestv = v
                        best = Float64(dd)
                e0 = w0 - w1 * best * best
                e1 = -best
            var inv = 1.0 / sqrt(0.5 * (e0 * e0 + e1 * e1) + 1e-6)
            var h0 = e0 * inv
            var h1 = e1 * inv
            var qr0 = h0 * q0
            var qr1 = h0 * q1
            var kr0 = h0
            var vr0 = h1 * v0
            var qi = 1.0 / sqrt(0.5 * (qr0 * qr0 + qr1 * qr1) + 1e-6)
            var ki = 1.0 / sqrt(0.5 * (kr0 * kr0 + 0.0) + 1e-6)
            var q0r = qr0 * qi
            var q1r = qr1 * qi
            var k0r = kr0 * ki
            var cs = Float64(cos(Float32(Float64(pos) * om)))
            var sn = Float64(sin(Float32(Float64(pos) * om)))
            var Q0 = q0r * cs - q1r * sn
            var Q1 = q0r * sn + q1r * cs
            var K0 = k0r * cs - 0.0 * sn
            var K1 = k0r * sn + 0.0 * cs
            Kc[(b * 42 + pos) * 2] = K0
            Kc[(b * 42 + pos) * 2 + 1] = K1
            Vc[(b * 42 + pos) * 2] = vr0
            Vc[(b * 42 + pos) * 2 + 1] = 0.0
            var mx: Float64 = -1e300
            for t in range(pos + 1):
                var s = (Q0 * Kc[(b * 42 + t) * 2] +
                    Q1 * Kc[(b * 42 + t) * 2 + 1]) * scale
                if s > mx:
                    mx = s
            var denom: Float64 = 0.0
            var at0: Float64 = 0.0
            for t in range(pos + 1):
                var e = exp((Q0 * Kc[(b * 42 + t) * 2] +
                    Q1 * Kc[(b * 42 + t) * 2 + 1]) * scale - mx)
                denom += e
                at0 += e * Vc[(b * 42 + t) * 2]
            at0 = at0 / denom
            var f0 = e0
            var f1 = e1 + at0
            var mn = 1.0 / sqrt(0.5 * (f0 * f0 + f1 * f1) + 1e-6)
            var mh0 = f0 * mn
            var mh1 = f1 * mn
            var g0 = mh0 * a + mh1 * c
            var g1 = mh0 * (a - c / 1000.0) + mh1 * c
            var mix0 = g0 / (1.0 + exp(-g0)) * mh0
            var mix1 = g1 / (1.0 + exp(-g1)) * mh0
            f1 = f1 + carry * (mix1 - mix0)
            h[(b * 42 + pos) * 2] = f0
            h[(b * 42 + pos) * 2 + 1] = f1
    # compare logits: for each (b, step, d): o0/o1 from h[b, 30+step]
    var bad = 0
    for b in range(B):
        for step in range(11):
            var pos = 31 + step
            var inv = 1.0 / sqrt(0.5 * (h[(b * 42 + pos - 1) * 2] *
                h[(b * 42 + pos - 1) * 2] +
                h[(b * 42 + pos - 1) * 2 + 1] *
                h[(b * 42 + pos - 1) * 2 + 1]) + 1e-6)
            var o0 = h[(b * 42 + pos - 1) * 2] * inv * n0w
            var o1 = h[(b * 42 + pos - 1) * 2 + 1] * inv * n1w
            for dd in range(10):
                var want = o0 * (w0 - w1 * Float64(dd) * Float64(dd)) \
                    + o1 * (-Float64(dd))
                var got = Float64(ho[(b * 11 + step) * 10 + dd])
                var df = got - want
                if df < 0: df = -df
                var wabs = want
                if wabs < 0.0:
                    wabs = -wabs
                var tol = 2e-3 + 2e-3 * wabs
                if df > tol:
                    bad += 1
    print("case B=", B, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[100](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[10000](ctx, 0x3333333):
        print("FAILED")
        return
    print("adder-transformer mojo: all ok")
