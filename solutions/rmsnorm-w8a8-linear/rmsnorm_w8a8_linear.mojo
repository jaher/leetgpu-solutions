# Fused RMSNorm and W8A8 Linear (LeetGPU #149, hard) — Modular Mojo
# GPU kernels on the GB10. RMSNorm (eps 1e-6) -> per-token symmetric
# int8 quant (round-half-away-from-zero within tolerance — the
# statement allows boundary wiggle) -> int64-exact dot with W rows ->
# dequant s_i·w_scale_j·dot.
# Two kernels: quant (thread per row, fp64), dot (thread per (i, j),
# fp64 fold of int products — exact for |q·W| ≤ 127·127·K < 2^53).
# Mojo 1.2.0, max.gpu.
from std.math import ceil, floor, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def quant_kernel(x: Pointer[Float32, MutAnyOrigin],
                 g: Pointer[Float32, MutAnyOrigin],
                 q: Pointer[Int32, MutAnyOrigin],
                 s: Pointer[Float32, MutAnyOrigin],
                 K: Int32, M: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(M):
        var kk = Int(K)
        var ms: Float64 = 0.0
        var j: Int = 0
        while j < kk:
            var xv = Float64(x.unsafe_offset(i * kk + j)[])
            ms += xv * xv
            j += 1
        var r = 1.0 / sqrt(ms / Float64(kk) + 1e-6)
        var amax: Float64 = 0.0
        j = 0
        while j < kk:
            var yv = Float64(x.unsafe_offset(i * kk + j)[]) * r * \
                Float64(g.unsafe_offset(j)[])
            var av = yv if yv > 0 else -yv
            if av > amax:
                amax = av
            j += 1
        var sv = amax / 127.0
        s.unsafe_offset(i)[] = Float32(sv)
        j = 0
        while j < kk:
            var yv = Float64(x.unsafe_offset(i * kk + j)[]) * r * \
                Float64(g.unsafe_offset(j)[])
            var qv: Float64 = 0.0
            if sv > 0.0:
                var frac = yv / sv
                # round-half-away-from-zero
                if frac >= 0.0:
                    qv = floor(frac + 0.5)
                else:
                    qv = ceil(frac - 0.5)
                if qv > 127.0:
                    qv = 127.0
                if qv < -127.0:
                    qv = -127.0
            q.unsafe_offset(i * kk + j)[] = Int32(qv)
            j += 1


def dot_kernel(q: Pointer[Int32, MutAnyOrigin],
               w: Pointer[Int8, MutAnyOrigin],
               s: Pointer[Float32, MutAnyOrigin],
               ws: Pointer[Float32, MutAnyOrigin],
               o: Pointer[Float32, MutAnyOrigin],
               K: Int32, N: Int32, M: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(M) * Int(N):
        var i = t // Int(N)
        var j = t % Int(N)
        var acc: Float64 = 0.0
        var k: Int = 0
        while k < Int(K):
            acc += Float64(q.unsafe_offset(i * Int(K) + k)[]) * \
                Float64(w.unsafe_offset(j * Int(K) + k)[])
            k += 1
        var sv = Float64(s.unsafe_offset(i)[])
        var wsv = Float64(ws.unsafe_offset(j)[])
        o.unsafe_offset(t)[] = Float32(sv * wsv * acc)


def run_case[Mn: Int, Nn: Int, Kn: Int](ctx: DeviceContext, seed: UInt64,
        kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random; 2: zero row; 3: outlier
    comptime m_n = Mn
    comptime n_n = Nn
    comptime k_n = Kn
    var hx = ctx.enqueue_create_host_buffer[DType.float32](m_n * k_n)
    var hg = ctx.enqueue_create_host_buffer[DType.float32](k_n)
    var hw = ctx.enqueue_create_host_buffer[DType.int8](n_n * k_n)
    var hws = ctx.enqueue_create_host_buffer[DType.float32](n_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](m_n * n_n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        hx[0] = 3.0
        hx[1] = -1.0
        hx[2] = 0.0
        hx[3] = 1.0
        hx[4] = 1.0
        hx[5] = 1.0
        hx[6] = 1.0
        hx[7] = 1.0
        for j in range(k_n):
            hg[j] = 1.0
        hw[0] = 1
        hw[4] = 2
        hw[5] = -2
        hw[8] = 10
        hw[9] = 10
        hw[10] = 10
        hw[11] = 10
        hws[0] = 0.5
        hws[1] = 0.25
        hws[2] = 0.01
    else:
        for i in range(m_n * k_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            if kind == 2 and i >= k_n:
                hx[i] = 0.0  # row 1 all zero (M≥2)
            if kind == 3 and i >= k_n and i < 2 * k_n:
                hx[i] *= 60.0
        for j in range(k_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hg[j] = Float32((rng_state >> 33) % 1000) / 1000.0 + 0.5
        for i in range(n_n * k_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hw[i] = Int8((rng_state >> 33) % 255) - 127
        for j in range(n_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hws[j] = Float32((rng_state >> 33) % 1000) / 100000.0
    # fp64 host reference (same round-half-away)
    var rq = ctx.enqueue_create_host_buffer[DType.int32](m_n * k_n)
    var rs = ctx.enqueue_create_host_buffer[DType.float64](m_n)
    var rref = ctx.enqueue_create_host_buffer[DType.float64](m_n * n_n)
    ctx.synchronize()
    for i in range(m_n):
        var ms: Float64 = 0.0
        for j in range(k_n):
            var xv = Float64(hx[i * k_n + j])
            ms += xv * xv
        var r = 1.0 / sqrt(ms / Float64(k_n) + 1e-6)
        var amax: Float64 = 0.0
        for j in range(k_n):
            var yv = Float64(hx[i * k_n + j]) * r * Float64(hg[j])
            var av = yv if yv > 0 else -yv
            if av > amax:
                amax = av
        var sv = amax / 127.0
        rs[i] = sv
        for j in range(k_n):
            var yv = Float64(hx[i * k_n + j]) * r * Float64(hg[j])
            var qv: Float64 = 0.0
            if sv > 0.0:
                var frac = yv / sv
                if frac >= 0.0:
                    qv = floor(frac + 0.5)
                else:
                    qv = ceil(frac - 0.5)
                if qv > 127.0:
                    qv = 127.0
                if qv < -127.0:
                    qv = -127.0
            rq[i * k_n + j] = Int32(qv)
    for i in range(m_n):
        for j in range(n_n):
            var acc: Float64 = 0.0
            for k in range(k_n):
                acc += Float64(rq[i * k_n + k]) * Float64(hw[j * k_n + k])
            rref[i * n_n + j] = rs[i] * Float64(hws[j]) * acc
    # device path
    var dx = ctx.enqueue_create_buffer[DType.float32](m_n * k_n)
    var dg = ctx.enqueue_create_buffer[DType.float32](k_n)
    var dw = ctx.enqueue_create_buffer[DType.int8](n_n * k_n)
    var dws = ctx.enqueue_create_buffer[DType.float32](n_n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](m_n * n_n)
    var dq = ctx.enqueue_create_buffer[DType.int32](m_n * k_n)
    var ds = ctx.enqueue_create_buffer[DType.float32](m_n)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dg, src_buf=hg)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.enqueue_copy(dst_buf=dws, src_buf=hws)
    ctx.synchronize()
    ctx.enqueue_function[quant_kernel](dx, dg, dq, ds, Int32(k_n),
        Int32(m_n), grid_dim=(m_n + 255) // 256, block_dim=256)
    ctx.enqueue_function[dot_kernel](dq, dw, ds, dws, do_, Int32(k_n),
        Int32(n_n), Int32(m_n), grid_dim=(m_n * n_n + 255) // 256,
        block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(m_n * n_n):
        var got = Float64(ho[i])
        var want = rref[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-2 + 1e-2 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case M=", m_n, " N=", n_n, " K=", k_n, " kind=", kind,
        " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 3, 4](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[1, 8, 32](ctx, 0x1111111, 1):
        print("FAILED")
        return
    if not run_case[4, 8, 1](ctx, 0x2222222, 1):
        print("FAILED")
        return
    if not run_case[4, 8, 32](ctx, 0x3333333, 2):
        print("FAILED")
        return
    if not run_case[4, 8, 32](ctx, 0x4444444, 3):
        print("FAILED")
        return
    if not run_case[32, 64, 128](ctx, 0x5555555, 1):
        print("FAILED")
        return
    print("rmsnorm-w8a8-linear mojo: all ok")
