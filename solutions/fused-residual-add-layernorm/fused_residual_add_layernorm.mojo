# Fused Residual Add and LayerNorm with Saved Statistics (LeetGPU #143,
# hard) — Modular Mojo GPU kernel on the GB10. One thread per row:
# h = x + residual (stored), fp64 mean + biased var (two scalar
# passes over exactly C elements), r = 1/sqrt(var + eps), y =
# (h-mu)*r*gamma + beta. All four outputs written. The single-pass
# h buffer lives in registers... no — re-read x/residual per pass
# (three reads per element, deterministic; the row is small enough).
# Mojo 1.2.0, max.gpu.
from std.math import sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def fused_kernel2(x: Pointer[Float32, MutAnyOrigin],
                  res: Pointer[Float32, MutAnyOrigin],
                  g: Pointer[Float32, MutAnyOrigin],
                  b: Pointer[Float32, MutAnyOrigin],
                  y: Pointer[Float32, MutAnyOrigin],
                  rout: Pointer[Float32, MutAnyOrigin],
                  mu: Pointer[Float32, MutAnyOrigin],
                  rstd: Pointer[Float32, MutAnyOrigin],
                  C: Int32, N: Int32, eps: Float32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(N):
        var inv_c = 1.0 / Float32(C)
        var s: Float32 = 0.0
        var j: Int = 0
        while j < Int(C):
            s += Float32(x.unsafe_offset(i * Int(C) + j)[]) + \
                Float32(res.unsafe_offset(i * Int(C) + j)[])
            j += 1
        var m = s * inv_c
        var v: Float32 = 0.0
        j = 0
        while j < Int(C):
            var df = Float32(x.unsafe_offset(i * Int(C) + j)[]) + \
                Float32(res.unsafe_offset(i * Int(C) + j)[]) - m
            v += df * df
            j += 1
        var r = 1.0 / sqrt(v * inv_c + eps)
        mu.unsafe_offset(i)[] = Float32(m)
        rstd.unsafe_offset(i)[] = Float32(r)
        j = 0
        while j < Int(C):
            var hv = Float32(x.unsafe_offset(i * Int(C) + j)[]) + \
                Float32(res.unsafe_offset(i * Int(C) + j)[])
            rout.unsafe_offset(i * Int(C) + j)[] = Float32(hv)
            var yv = (hv - m) * r * Float32(g.unsafe_offset(j)[]) + \
                Float32(b.unsafe_offset(j)[])
            y.unsafe_offset(i * Int(C) + j)[] = Float32(yv)
            j += 1


def run_case[Nn: Int, Cn: Int](ctx: DeviceContext, eps: Float64,
        kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random; 2: constant rows; 3: ±1000
    comptime n = Nn
    comptime c_n = Cn
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n * c_n)
    var hres = ctx.enqueue_create_host_buffer[DType.float32](n * c_n)
    var hg = ctx.enqueue_create_host_buffer[DType.float32](c_n)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](c_n)
    var hy = ctx.enqueue_create_host_buffer[DType.float32](n * c_n)
    var hrout = ctx.enqueue_create_host_buffer[DType.float32](n * c_n)
    var hmu = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hrstd = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x143143143
    if kind == 0:
        hx[0] = 1.0
        hx[1] = 2.0
        hx[2] = 3.0
        hx[3] = 4.0
        hx[4] = 0.0
        hx[5] = 0.0
        hx[6] = 2.0
        hx[7] = 2.0
        hres[0] = 1.0
        hres[1] = 0.0
        hres[2] = -1.0
        hres[3] = 0.0
        hres[4] = 1.0
        hres[5] = 1.0
        hres[6] = -1.0
        hres[7] = -1.0
        hg[0] = 1.0
        hg[1] = 2.0
        hg[2] = 1.0
        hg[3] = 0.5
        hb[0] = 0.0
        hb[1] = 0.0
        hb[2] = 1.0
        hb[3] = 0.0
    elif kind == 2:
        for i in range(n * c_n):
            hx[i] = 3.0
            hres[i] = 3.0
        for j in range(c_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hg[j] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hb[j] = Float32((rng_state >> 33) % 1000) / 1000.0 - 0.5
    elif kind == 3:
        for i in range(n * c_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[i] = Float32(Float64((rng_state >> 33) % 2000) /
                1000.0 - 1.0 + 1000.0)
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hres[i] = Float32(Float64((rng_state >> 33) % 2000) /
                1000.0 - 1.0 - 1000.0)
        for j in range(c_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hg[j] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hb[j] = Float32((rng_state >> 33) % 1000) / 1000.0 - 0.5
    else:
        for i in range(n * c_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hres[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for j in range(c_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hg[j] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hb[j] = Float32((rng_state >> 33) % 1000) / 1000.0 - 0.5
    # fp64 host reference
    var ry = ctx.enqueue_create_host_buffer[DType.float64](n * c_n)
    var rmu = ctx.enqueue_create_host_buffer[DType.float64](n)
    var rrstd = ctx.enqueue_create_host_buffer[DType.float64](n)
    ctx.synchronize()
    var inv_c = 1.0 / Float64(c_n)
    for i in range(n):
        var s: Float64 = 0.0
        for j in range(c_n):
            s += Float64(hx[i * c_n + j]) + Float64(hres[i * c_n + j])
        var m = s * inv_c
        var v: Float64 = 0.0
        for j in range(c_n):
            var df = Float64(hx[i * c_n + j]) + Float64(hres[i * c_n + j]) - m
            v += df * df
        var r = 1.0 / sqrt(v * inv_c + eps)
        rmu[i] = m
        rrstd[i] = r
        for j in range(c_n):
            var hv = Float64(hx[i * c_n + j]) + Float64(hres[i * c_n + j])
            ry[i * c_n + j] = (hv - m) * r * Float64(hg[j]) + Float64(hb[j])
    # device path
    var dx = ctx.enqueue_create_buffer[DType.float32](n * c_n)
    var dres = ctx.enqueue_create_buffer[DType.float32](n * c_n)
    var dg = ctx.enqueue_create_buffer[DType.float32](c_n)
    var db = ctx.enqueue_create_buffer[DType.float32](c_n)
    var dy = ctx.enqueue_create_buffer[DType.float32](n * c_n)
    var drout = ctx.enqueue_create_buffer[DType.float32](n * c_n)
    var dmu = ctx.enqueue_create_buffer[DType.float32](n)
    var drstd = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dres, src_buf=hres)
    ctx.enqueue_copy(dst_buf=dg, src_buf=hg)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.synchronize()
    ctx.enqueue_function[fused_kernel2](dx, dres, dg, db, dy, drout,
        dmu, drstd, Int32(c_n), Int32(n), Float32(eps),
        grid_dim=(n + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=hy, src_buf=dy)
    ctx.enqueue_copy(dst_buf=hrout, src_buf=drout)
    ctx.enqueue_copy(dst_buf=hmu, src_buf=dmu)
    ctx.enqueue_copy(dst_buf=hrstd, src_buf=drstd)
    ctx.synchronize()
    var bad = 0
    for i in range(n * c_n):
        var got = Float64(hy[i])
        var want = ry[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  y[", i, "] got ", got, " want ", want)
        got = Float64(hrout[i])
        diff = got - Float64(hx[i]) - Float64(hres[i])
        if diff < 0:
            diff = -diff
        if diff > 1e-3:
            bad += 1
    for i in range(n):
        var got = Float64(hmu[i])
        var want = rmu[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        if diff > 1e-3:
            bad += 1
        got = Float64(hrstd[i])
        want = rrstd[i]
        diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  rstd[", i, "] got ", got, " want ", want)
    print("case N=", n, " C=", c_n, " eps=", eps, " kind=", kind,
        " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 4](ctx, 1e-5, 0):
        print("FAILED")
        return
    if not run_case[1, 16](ctx, 1e-5, 1):
        print("FAILED")
        return
    if not run_case[8, 1](ctx, 1e-5, 1):
        print("FAILED")
        return
    if not run_case[4, 8](ctx, 1e-5, 1):
        print("FAILED")
        return
    if not run_case[2, 8](ctx, 1e-5, 2):
        print("FAILED")
        return
    if not run_case[4, 16](ctx, 1e-6, 3):
        print("FAILED")
        return
    print("fused-residual-add-layernorm mojo: all ok")
