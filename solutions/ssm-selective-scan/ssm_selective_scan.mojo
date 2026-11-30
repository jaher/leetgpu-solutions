# SSM selective scan (LeetGPU #94, medium) — Modular Mojo GPU kernel
# on the GB10. Thread-per-(b, d) sequential scan (the #110 GAE
# pattern): one thread walks all T steps carrying the N-wide state
# in a row of a (D, N) scratch buffer owned exclusively by that
# thread (N <= 64; Mojo 1.2 has no register arrays, so the state
# lives in a per-(b,d) scratch row — one owner per row, no atomics).
# Per step: abar = exp(delta*A[d,n]) recomputed in fp64, state fold,
# then y = C-dot + skip*u written directly. The T-serial loop is the
# recurrence; parallelism is B*D threads.
# Mojo 1.2.0, max.gpu.
from std.math import exp
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def scan_kernel(u: Pointer[Float32, MutAnyOrigin],
                dl: Pointer[Float32, MutAnyOrigin],
                a: Pointer[Float32, MutAnyOrigin],
                bm: Pointer[Float32, MutAnyOrigin],
                c: Pointer[Float32, MutAnyOrigin],
                sk: Pointer[Float32, MutAnyOrigin],
                y: Pointer[Float32, MutAnyOrigin],
                hbuf: Pointer[Float64, MutAnyOrigin],
                T: Int32, D: Int32, N: Int32, B: Int32):
    var bd = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var d = bd % Int(D)
    # guard on the DECODED count B*D (grid-oversubscription: threads
    # bd >= B*D would scribble hbuf rows out of bounds — #105 lesson)
    if bd < Int(B) * Int(D):
        var b = bd // Int(D)
        var n: Int = 0
        while n < Int(N):
            hbuf.unsafe_offset(bd * Int(N) + n)[] = 0.0
            n += 1
        var t: Int = 0
        while t < Int(T):
            var dt = Float64(dl.unsafe_offset((b * Int(T) + t) * Int(D) + d)[])
            var ut = Float64(u.unsafe_offset((b * Int(T) + t) * Int(D) + d)[])
            var yacc: Float64 = 0.0
            n = 0
            while n < Int(N):
                var av = Float64(a.unsafe_offset(d * Int(N) + n)[])
                var abar = exp(dt * av)
                var bv = Float64(bm.unsafe_offset((b * Int(T) + t) * Int(N) + n)[])
                var hnew = abar * hbuf.unsafe_offset(bd * Int(N) + n)[] + \
                    dt * bv * ut
                hbuf.unsafe_offset(bd * Int(N) + n)[] = hnew
                var cv = Float64(c.unsafe_offset((b * Int(T) + t) * Int(N) + n)[])
                yacc += cv * hnew
                n += 1
            var skv = Float64(sk.unsafe_offset(d)[])
            y.unsafe_offset((b * Int(T) + t) * Int(D) + d)[] = \
                Float32(yacc + skv * ut)
            t += 1


def run_case[Bt: Int, T: Int, D: Int, N: Int](ctx: DeviceContext,
        seed: UInt64, kind: Int) raises -> Bool:
    comptime bt = Bt
    comptime t = T
    comptime d = D
    comptime n = N
    var hu = ctx.enqueue_create_host_buffer[DType.float32](bt * t * d)
    var hdl = ctx.enqueue_create_host_buffer[DType.float32](bt * t * d)
    var ha = ctx.enqueue_create_host_buffer[DType.float32](d * n)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](bt * t * n)
    var hc = ctx.enqueue_create_host_buffer[DType.float32](bt * t * n)
    var hsk = ctx.enqueue_create_host_buffer[DType.float32](d)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](bt * t * d)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(bt * t * d):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        var r = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        hu[i] = 0.0 if kind == 1 else r
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        var r2 = Float32((rng_state >> 33) % 1000) / 1000.0 + 0.01
        hdl[i] = 0.0 if kind == 2 else r2
    for i in range(d * n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = -(Float32((rng_state >> 33) % 1000) / 1000.0 + 0.01)
    for i in range(bt * t * n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hb[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hc[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    for i in range(d):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hsk[i] = Float32((rng_state >> 33) % 1000) / 1000.0
    # host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](bt * t * d)
    var hbuf = ctx.enqueue_create_host_buffer[DType.float64](bt * d * n)
    ctx.synchronize()
    for i in range(bt * d * n):
        hbuf[i] = 0.0
    for b in range(bt):
        for i in range(d * n):
            hbuf[b * d * n + i] = 0.0
        for tt in range(t):
            for dd in range(d):
                var dt = Float64(hdl[(b * t + tt) * d + dd])
                var ut = Float64(hu[(b * t + tt) * d + dd])
                var yacc: Float64 = 0.0
                for nn in range(n):
                    var av = Float64(ha[dd * n + nn])
                    var abar = exp(dt * av)
                    var bv = Float64(hb[(b * t + tt) * n + nn])
                    var hnew = abar * hbuf[(b * d + dd) * n + nn] + \
                        dt * bv * ut
                    hbuf[(b * d + dd) * n + nn] = hnew
                    var cv = Float64(hc[(b * t + tt) * n + nn])
                    yacc += cv * hnew
                href[(b * t + tt) * d + dd] = yacc + Float64(hsk[dd]) * ut
    # device path
    var du = ctx.enqueue_create_buffer[DType.float32](bt * t * d)
    var ddl = ctx.enqueue_create_buffer[DType.float32](bt * t * d)
    var da = ctx.enqueue_create_buffer[DType.float32](d * n)
    var db = ctx.enqueue_create_buffer[DType.float32](bt * t * n)
    var dc = ctx.enqueue_create_buffer[DType.float32](bt * t * n)
    var dsk = ctx.enqueue_create_buffer[DType.float32](d)
    var do_ = ctx.enqueue_create_buffer[DType.float32](bt * t * d)
    var dh = ctx.enqueue_create_buffer[DType.float64](bt * d * n)
    ctx.enqueue_copy(dst_buf=du, src_buf=hu)
    ctx.enqueue_copy(dst_buf=ddl, src_buf=hdl)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.enqueue_copy(dst_buf=dc, src_buf=hc)
    ctx.enqueue_copy(dst_buf=dsk, src_buf=hsk)
    ctx.synchronize()
    var nthreads = bt * d
    ctx.enqueue_function[scan_kernel](du, ddl, da, db, dc, dsk, do_, dh,
        Int32(t), Int32(d), Int32(n), Int32(bt),
        grid_dim=(nthreads + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(bt * t * d):
        var got = Float64(ho[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case B=", bt, " T=", t, " D=", d, " N=", n, " kind=", kind,
        " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 1, 1, 4](ctx, 0x1111111, 0):
        print("FAILED")
        return
    if not run_case[1, 4, 4, 4](ctx, 0x2222222, 1):
        print("FAILED")
        return
    if not run_case[2, 4, 4, 4](ctx, 0x3333333, 2):
        print("FAILED")
        return
    if not run_case[2, 30, 12, 4](ctx, 0x4444444, 0):
        print("FAILED")
        return
    if not run_case[2, 128, 32, 16](ctx, 0x5555555, 0):
        print("FAILED")
        return
    if not run_case[4, 256, 64, 16](ctx, 0x6666666, 0):
        print("FAILED")
        return
    print("ssm-selective-scan mojo: all ok")
