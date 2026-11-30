# Fused AdamW (LeetGPU #127, medium) — Modular Mojo GPU kernel on the
# GB10. Single fused elementwise step, thread per element, fp64:
#   p *= (1 - lr*wd); m = b1*m + (1-b1)g; v = b2*v + (1-b2)g^2;
#   p -= lr * (m/(1-b1^t)) / (sqrt(v/(1-b2^t)) + eps)
# all stores in place (params/m/v). Mojo 1.2.0, max.gpu.
from std.math import sqrt, pow
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def adamw_kernel(p: Pointer[Float32, MutAnyOrigin],
                 g: Pointer[Float32, MutAnyOrigin],
                 m: Pointer[Float32, MutAnyOrigin],
                 v: Pointer[Float32, MutAnyOrigin],
                 N: Int32, lr: Float64, b1: Float64, b2: Float64,
                 eps: Float64, wd: Float64, pow1: Float64,
                 pow2: Float64):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(N):
        var pv = Float64(p.unsafe_offset(i)[])
        var gv = Float64(g.unsafe_offset(i)[])
        var mv = Float64(m.unsafe_offset(i)[])
        var vv = Float64(v.unsafe_offset(i)[])
        pv *= 1.0 - lr * wd
        mv = b1 * mv + (1.0 - b1) * gv
        vv = b2 * vv + (1.0 - b2) * gv * gv
        var m_hat = mv / pow1
        var v_hat = vv / pow2
        pv -= lr * m_hat / (sqrt(v_hat) + eps)
        p.unsafe_offset(i)[] = Float32(pv)
        m.unsafe_offset(i)[] = Float32(mv)
        v.unsafe_offset(i)[] = Float32(vv)


def run_case[N: Int](ctx: DeviceContext, kind: Int, lr: Float64,
        wd: Float64, t: Int) raises -> Bool:
    # kind 0: statement ex1; 1: statement ex2; 2: random t>1; 3: wd=1;
    # 4: zero betas; 5: eps=1e-2; 6: prefilled moments
    comptime n = N
    var hp = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hg = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hm = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x127127127
    if kind == 0:
        hp[0] = 1.0
        hp[1] = -1.0
        hg[0] = 0.1
        hg[1] = -0.1
        hm[0] = 0.0
        hm[1] = 0.0
        hv[0] = 0.0
        hv[1] = 0.0
    elif kind == 1:
        hp[0] = 1.0
        hg[0] = 0.5
        hm[0] = 0.0
        hv[0] = 0.0
    else:
        for i in range(n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hp[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hg[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            if kind == 6:
                rng_state = rng_state * 6364136223846793005 + 1442695040888963407
                hm[i] = Float32((rng_state >> 33) % 100) / 1000.0 - 0.05
                rng_state = rng_state * 6364136223846793005 + 1442695040888963407
                hv[i] = Float32((rng_state >> 33) % 100) / 1000.0
            else:
                hm[i] = 0.0
                hv[i] = 0.0
    var b1 = 0.9
    var b2 = 0.999
    var eps = 1e-8
    if kind == 4:
        b1 = 0.0
        b2 = 0.0
    if kind == 5:
        eps = 1e-2
    # fp64 host reference
    var rp = ctx.enqueue_create_host_buffer[DType.float64](n)
    var rm = ctx.enqueue_create_host_buffer[DType.float64](n)
    var rv = ctx.enqueue_create_host_buffer[DType.float64](n)
    ctx.synchronize()
    var pow1 = 1.0 - b1 ** Float64(t)
    var pow2 = 1.0 - b2 ** Float64(t)
    for i in range(n):
        var pv = Float64(hp[i]) * (1.0 - lr * wd)
        var mv = b1 * Float64(hm[i]) + (1.0 - b1) * Float64(hg[i])
        var vv = b2 * Float64(hv[i]) + (1.0 - b2) * Float64(hg[i]) ** 2
        pv -= lr * (mv / pow1) / (sqrt(vv / pow2) + eps)
        rp[i] = pv
        rm[i] = mv
        rv[i] = vv
    # device path
    var dp = ctx.enqueue_create_buffer[DType.float32](n)
    var dg = ctx.enqueue_create_buffer[DType.float32](n)
    var dm = ctx.enqueue_create_buffer[DType.float32](n)
    var dv = ctx.enqueue_create_buffer[DType.float32](n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hom = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hov = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=dp, src_buf=hp)
    ctx.enqueue_copy(dst_buf=dg, src_buf=hg)
    ctx.enqueue_copy(dst_buf=dm, src_buf=hm)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.synchronize()
    ctx.enqueue_function[adamw_kernel](dp, dg, dm, dv, Int32(n),
        Float64(lr), Float64(b1), Float64(b2), Float64(eps),
        Float64(wd), Float64(pow1), Float64(pow2),
        grid_dim=(n + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=dp)
    ctx.enqueue_copy(dst_buf=hom, src_buf=dm)
    ctx.enqueue_copy(dst_buf=hov, src_buf=dv)
    ctx.synchronize()
    var bad = 0
    for i in range(n):
        var got = Float64(ho[i])
        var want = rp[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  p[", i, "] got ", got, " want ", want)
        got = Float64(hom[i])
        want = rm[i]
        diff = got - want
        if diff < 0:
            diff = -diff
        awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
        got = Float64(hov[i])
        want = rv[i]
        diff = got - want
        if diff < 0:
            diff = -diff
        awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
    print("case N=", n, " kind=", kind, " t=", t, " lr=", lr,
        " wd=", wd, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2](ctx, 0, 0.1, 0.0, 1):
        print("FAILED")
        return
    if not run_case[1](ctx, 1, 0.1, 0.01, 1):
        print("FAILED")
        return
    if not run_case[64](ctx, 2, 0.01, 0.1, 5):
        print("FAILED")
        return
    if not run_case[64](ctx, 3, 0.05, 1.0, 1):
        print("FAILED")
        return
    if not run_case[64](ctx, 4, 0.1, 0.0, 3):
        print("FAILED")
        return
    if not run_case[64](ctx, 5, 0.1, 0.0, 1):
        print("FAILED")
        return
    if not run_case[64](ctx, 6, 0.01, 0.05, 100000):
        print("FAILED")
        return
    print("fused-adamw mojo: all ok")
