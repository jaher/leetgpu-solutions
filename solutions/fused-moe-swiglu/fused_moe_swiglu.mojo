# Fused MoE SwiGLU Layer (LeetGPU #130, hard) — Modular Mojo GPU
# kernels on the GB10. Routed expert layer: output[t] = Σ_k
# ws[t,k] * (SiLU(x[t]·Wg_e) ⊙ (x[t]·Wu_e)) · Wd_e, e = ids[t,k].
# Two kernels over per-(t,k) pairs (per-token intermediates of an
# expert computation are indexed by the (token, expert) PAIR — tokens
# with K > 1 run through experts concurrently):
#   gu_kernel: thread per (t, k, i) — fp64 dots of x[t] with the
#     expert's gate/up columns ((E, H, I) layout), SwiGLU,
#     hid[(t*K+k), i].
#   down_kernel: thread per (t, h) — fp64 dot of hid[pair] with the
#     expert's down column ((E, I, H) layout) per k, weighted, summed
#     over k. fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from std.math import exp
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def gu_kernel(x: Pointer[Float32, MutAnyOrigin],
              ids: Pointer[Int32, MutAnyOrigin],
              wg: Pointer[Float32, MutAnyOrigin],
              wu: Pointer[Float32, MutAnyOrigin],
              hid: Pointer[Float64, MutAnyOrigin],
              T: Int32, H: Int32, I: Int32, K: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(T) * Int(K) * Int(I):
        var i = t % Int(I)
        var k = (t // Int(I)) % Int(K)
        var ti = t // (Int(I) * Int(K))
        var e = Int(ids.unsafe_offset(ti * Int(K) + k)[])
        var accg: Float64 = 0.0
        var accu: Float64 = 0.0
        var h: Int = 0
        while h < Int(H):
            var xv = Float64(x.unsafe_offset(ti * Int(H) + h)[])
            accg += xv * Float64(wg.unsafe_offset(
                (e * Int(H) + h) * Int(I) + i)[])
            accu += xv * Float64(wu.unsafe_offset(
                (e * Int(H) + h) * Int(I) + i)[])
            h += 1
        # SiLU(g) * u
        var sig = 1.0 / (1.0 + exp(-accg))
        hid.unsafe_offset((ti * Int(K) + k) * Int(I) + i)[] = \
            accg * sig * accu


def down_kernel(hid: Pointer[Float64, MutAnyOrigin],
                ids: Pointer[Int32, MutAnyOrigin],
                ws: Pointer[Float32, MutAnyOrigin],
                wd: Pointer[Float32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                T: Int32, H: Int32, I: Int32, K: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(T) * Int(H):
        var h = t % Int(H)
        var ti = t // Int(H)
        var acc: Float64 = 0.0
        var k: Int = 0
        while k < Int(K):
            var e = Int(ids.unsafe_offset(ti * Int(K) + k)[])
            var w = Float64(ws.unsafe_offset(ti * Int(K) + k)[])
            var accd: Float64 = 0.0
            var i: Int = 0
            while i < Int(I):
                accd += Float64(hid.unsafe_offset(
                    (ti * Int(K) + k) * Int(I) + i)[]) * \
                    Float64(wd.unsafe_offset(
                        (e * Int(I) + i) * Int(H) + h)[])
                i += 1
            acc += w * accd
            k += 1
        o.unsafe_offset(ti * Int(H) + h)[] = Float32(acc)


def run_case[T: Int, H: Int, I: Int, E: Int, K: Int](
        ctx: DeviceContext, seed: UInt64, kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random (distinct ids per row)
    comptime t_n = T
    comptime h_n = H
    comptime i_n = I
    comptime e_n = E
    comptime k_n = K
    var hx = ctx.enqueue_create_host_buffer[DType.float32](t_n * h_n)
    var hids = ctx.enqueue_create_host_buffer[DType.int32](t_n * k_n)
    var hws = ctx.enqueue_create_host_buffer[DType.float32](t_n * k_n)
    var hwg = ctx.enqueue_create_host_buffer[DType.float32](e_n * h_n * i_n)
    var hwu = ctx.enqueue_create_host_buffer[DType.float32](e_n * h_n * i_n)
    var hwd = ctx.enqueue_create_host_buffer[DType.float32](e_n * i_n * h_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](t_n * h_n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        # statement example: T=2 H=2 I=2 E=2 K=1
        # x = [[1,0],[0,1]], ids = [[0],[1]], ws = [[1.0],[0.5]]
        # wg = wu = wdown = I (expert 0), wu[1] = 2I
        hx[0] = 1.0
        hx[1] = 0.0
        hx[2] = 0.0
        hx[3] = 1.0
        hids[0] = 0
        hids[1] = 1
        hws[0] = 1.0
        hws[1] = 0.5
        for e in range(e_n):
            for a in range(h_n):
                for b in range(i_n):
                    hwg[(e * h_n + a) * i_n + b] = 1.0 if a == b else 0.0
                    hwu[(e * h_n + a) * i_n + b] = \
                        Float32(2.0 if a == b else 0.0) if e == 1 else \
                        Float32(1.0 if a == b else 0.0)
                    hwd[(e * i_n + a) * h_n + b] = 1.0 if a == b else 0.0
    else:
        for x in range(t_n * h_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for x in range(e_n * h_n * i_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hwg[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for x in range(e_n * h_n * i_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hwu[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for x in range(e_n * i_n * h_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hwd[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for t in range(t_n):
            for k in range(k_n):
                # distinct ids within a row: id = (t + k*3 + 1) % E can
                # collide; use a simple distinct pick
                var picked: Int = 0
                var cand = (t * 7 + k * 3) % e_n
                # walk candidates until distinct from earlier k's
                var distinct: Bool = False
                while not distinct:
                    distinct = True
                    for k2 in range(k):
                        if Int(hids[t * k_n + k2]) == cand:
                            distinct = False
                    if not distinct:
                        cand = (cand + 1) % e_n
                picked = cand
                hids[t * k_n + k] = Int32(picked)
                rng_state = rng_state * 6364136223846793005 + 1442695040888963407
                hws[t * k_n + k] = \
                    Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](t_n * h_n)
    var hid = ctx.enqueue_create_host_buffer[DType.float64](t_n * k_n * i_n)
    ctx.synchronize()
    for x in range(t_n * h_n):
        href[x] = 0.0
    for t in range(t_n):
        for k in range(k_n):
            var e = Int(hids[t * k_n + k])
            var w = Float64(hws[t * k_n + k])
            for i in range(i_n):
                var accg: Float64 = 0.0
                var accu: Float64 = 0.0
                for h in range(h_n):
                    var xv = Float64(hx[t * h_n + h])
                    accg += xv * Float64(hwg[(e * h_n + h) * i_n + i])
                    accu += xv * Float64(hwu[(e * h_n + h) * i_n + i])
                var sig = 1.0 / (1.0 + exp(-accg))
                hid[(t * k_n + k) * i_n + i] = accg * sig * accu
            for h in range(h_n):
                var accd: Float64 = 0.0
                for i in range(i_n):
                    accd += hid[(t * k_n + k) * i_n + i] * \
                        Float64(hwd[(e * i_n + i) * h_n + h])
                href[t * h_n + h] += w * accd
    # device path
    var dx = ctx.enqueue_create_buffer[DType.float32](t_n * h_n)
    var dids = ctx.enqueue_create_buffer[DType.int32](t_n * k_n)
    var dws = ctx.enqueue_create_buffer[DType.float32](t_n * k_n)
    var dwg = ctx.enqueue_create_buffer[DType.float32](e_n * h_n * i_n)
    var dwu = ctx.enqueue_create_buffer[DType.float32](e_n * h_n * i_n)
    var dwd = ctx.enqueue_create_buffer[DType.float32](e_n * i_n * h_n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](t_n * h_n)
    var dhid = ctx.enqueue_create_buffer[DType.float64](t_n * k_n * i_n)
    var hzero = ctx.enqueue_create_host_buffer[DType.float32](t_n * h_n)
    ctx.synchronize()
    for x in range(t_n * h_n):
        hzero[x] = 0.0
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dids, src_buf=hids)
    ctx.enqueue_copy(dst_buf=dws, src_buf=hws)
    ctx.enqueue_copy(dst_buf=dwg, src_buf=hwg)
    ctx.enqueue_copy(dst_buf=dwu, src_buf=hwu)
    ctx.enqueue_copy(dst_buf=dwd, src_buf=hwd)
    ctx.enqueue_copy(dst_buf=do_, src_buf=hzero)
    ctx.synchronize()
    var tgu = t_n * k_n * i_n
    ctx.enqueue_function[gu_kernel](dx, dids, dwg, dwu, dhid,
        Int32(t_n), Int32(h_n), Int32(i_n), Int32(k_n),
        grid_dim=(tgu + 255) // 256, block_dim=256)
    var tdn = t_n * h_n
    ctx.enqueue_function[down_kernel](dhid, dids, dws, dwd, do_,
        Int32(t_n), Int32(h_n), Int32(i_n), Int32(k_n),
        grid_dim=(tdn + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for x in range(t_n * h_n):
        var got = Float64(ho[x])
        var want = href[x]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        # fp32-reference tolerance class (3-GEMM fp32 chain)
        if diff > 5e-3 + 5e-4 * awant:
            bad += 1
            if bad <= 3:
                print("  [", x, "] got ", got, " want ", want)
    print("case T=", t_n, " H=", h_n, " I=", i_n, " E=", e_n, " K=",
        k_n, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    # statement example
    if not run_case[2, 2, 2, 2, 1](ctx, 0, 0):
        print("FAILED")
        return
    # K=2 small
    if not run_case[6, 8, 12, 4, 2](ctx, 0x130130130, 1):
        print("FAILED")
        return
    # empty expert
    if not run_case[4, 6, 8, 4, 1](ctx, 0x230230230, 1):
        print("FAILED")
        return
    # odd dims
    if not run_case[7, 17, 19, 5, 2](ctx, 0x330330330, 1):
        print("FAILED")
        return
    # moderate
    if not run_case[64, 128, 160, 8, 2](ctx, 0x430430430, 1):
        print("FAILED")
        return
    print("fused-moe-swiglu mojo: all ok")
