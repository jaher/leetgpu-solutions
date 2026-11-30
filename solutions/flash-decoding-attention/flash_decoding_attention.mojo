# Flash Decoding Attention (LeetGPU #141, hard) — Modular Mojo GPU
# kernel on the GB10. Long-context decode SDPA: thread per (t, h),
# two passes over the full cache S (max, then z + V-accumulator) in
# fp64; head column slices of the (S, H, D) layout; scale 1/sqrt(D).
# fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from std.math import exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def fd_kernel2(q: Pointer[Float32, MutAnyOrigin],
               k: Pointer[Float32, MutAnyOrigin],
               v: Pointer[Float32, MutAnyOrigin],
               o: Pointer[Float32, MutAnyOrigin],
               S: Int32, H: Int32, D: Int32, T: Int32):
    # thread per (t, h, d): each thread redundantly recomputes the
    # score dots (all d of them per key — deterministic) to fold mx and
    # z, then accumulates ITS OWN output feature; final divide.
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(T) * Int(H) * Int(D):
        var d = t % Int(D)
        var h = (t // Int(D)) % Int(H)
        var ti = t // (Int(D) * Int(H))
        var scale = 1.0 / sqrt(Float64(D))
        var mx: Float64 = -1e30
        var s: Int = 0
        while s < Int(S):
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < Int(D):
                acc += Float64(q.unsafe_offset(
                    (ti * Int(H) + h) * Int(D) + e)[]) * \
                    Float64(k.unsafe_offset(
                        (s * Int(H) + h) * Int(D) + e)[])
                e += 1
            var sc = acc * scale
            if sc > mx:
                mx = sc
            s += 1
        var z: Float64 = 0.0
        var accv: Float64 = 0.0
        s = 0
        while s < Int(S):
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < Int(D):
                acc += Float64(q.unsafe_offset(
                    (ti * Int(H) + h) * Int(D) + e)[]) * \
                    Float64(k.unsafe_offset(
                        (s * Int(H) + h) * Int(D) + e)[])
                e += 1
            var w = exp(acc * scale - mx)
            z += w
            accv += w * Float64(v.unsafe_offset(
                (s * Int(H) + h) * Int(D) + d)[])
            s += 1
        o.unsafe_offset((ti * Int(H) + h) * Int(D) + d)[] = \
            Float32(accv / z)


def run_case[Tn: Int, Sn: Int, Hn: Int, Dn: Int](ctx: DeviceContext,
        seed: UInt64, kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random
    comptime t_n = Tn
    comptime s_n = Sn
    comptime h_n = Hn
    comptime d_n = Dn
    var hq = ctx.enqueue_create_host_buffer[DType.float32](t_n * h_n * d_n)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](s_n * h_n * d_n)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](s_n * h_n * d_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](t_n * h_n * d_n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        hq[0] = 1.0
        hq[1] = 0.0
        hq[2] = 0.0
        hq[3] = 1.0
        hk[0] = 1.0
        hk[1] = 0.0
        hk[2] = 0.0
        hk[3] = 1.0
        hk[4] = 1.0
        hk[5] = 1.0
        hv[0] = 1.0
        hv[1] = 2.0
        hv[2] = 3.0
        hv[3] = 4.0
        hv[4] = 5.0
        hv[5] = 6.0
    else:
        for i in range(t_n * h_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hq[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(s_n * h_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hk[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hv[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference
    var rref = ctx.enqueue_create_host_buffer[DType.float64](t_n * h_n * d_n)
    ctx.synchronize()
    var scale = 1.0 / Float64(d_n) ** 0.5
    for ti in range(t_n):
        for h in range(h_n):
            var mx: Float64 = -1e30
            for s in range(s_n):
                var acc: Float64 = 0.0
                for e in range(d_n):
                    acc += Float64(hq[(ti * h_n + h) * d_n + e]) * \
                        Float64(hk[(s * h_n + h) * d_n + e])
                var sc = acc * scale
                if sc > mx:
                    mx = sc
            var z: Float64 = 0.0
            for s in range(s_n):
                var acc: Float64 = 0.0
                for e in range(d_n):
                    acc += Float64(hq[(ti * h_n + h) * d_n + e]) * \
                        Float64(hk[(s * h_n + h) * d_n + e])
                z += exp(acc * scale - mx)
            for e in range(d_n):
                var acc: Float64 = 0.0
                for s in range(s_n):
                    var acc2: Float64 = 0.0
                    for e2 in range(d_n):
                        acc2 += Float64(hq[(ti * h_n + h) * d_n + e2]) * \
                            Float64(hk[(s * h_n + h) * d_n + e2])
                    acc += exp(acc2 * scale - mx) * Float64(
                        hv[(s * h_n + h) * d_n + e])
                rref[(ti * h_n + h) * d_n + e] = acc / z
    # device path
    var dq = ctx.enqueue_create_buffer[DType.float32](t_n * h_n * d_n)
    var dk = ctx.enqueue_create_buffer[DType.float32](s_n * h_n * d_n)
    var dv = ctx.enqueue_create_buffer[DType.float32](s_n * h_n * d_n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](t_n * h_n * d_n)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.synchronize()
    var total = t_n * h_n * d_n
    ctx.enqueue_function[fd_kernel2](dq, dk, dv, do_, Int32(s_n),
        Int32(h_n), Int32(d_n), Int32(t_n), grid_dim=(total + 255) // 256,
        block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(t_n * h_n * d_n):
        var got = Float64(ho[i])
        var want = rref[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case T=", t_n, " S=", s_n, " H=", h_n, " D=", d_n,
        " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 3, 1, 2](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[1, 1, 2, 8](ctx, 0x1111111, 1):
        print("FAILED")
        return
    if not run_case[2, 64, 4, 256](ctx, 0x2222222, 1):
        print("FAILED")
        return
    if not run_case[16, 128, 8, 64](ctx, 0x3333333, 1):
        print("FAILED")
        return
    if not run_case[4, 512, 8, 128](ctx, 0x4444444, 1):
        print("FAILED")
        return
    print("flash-decoding-attention mojo: all ok")
