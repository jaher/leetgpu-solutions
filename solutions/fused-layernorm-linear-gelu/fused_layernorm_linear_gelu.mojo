# Fused LayerNorm Linear GELU (LeetGPU #131, medium) — Modular Mojo
# GPU kernels on the GB10. LN (biased var) → linear+bias → exact erf
# GELU, three kernels (fp64):
#   stats_kernel: thread per row — mean/var passes, rstd stored.
#   gemm_kernel: thread per (m, n) — h = Σ_k xhat[m,k]·W[k,n] with
#     xhat recomputed from x/mu/rstd/gamma/beta, + bias[n].
#   gelu_kernel: elementwise y = h/2·(1 + erf(h/√2)).
# fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from std.math import erf, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def stats_kernel(x: Pointer[Float32, MutAnyOrigin],
                 mu: Pointer[Float32, MutAnyOrigin],
                 rstd: Pointer[Float32, MutAnyOrigin],
                 K: Int32, eps: Float64):
    var i = Int(block_idx.x)
    var inv_k = 1.0 / Float64(K)
    var s: Float64 = 0.0
    var k: Int = 0
    while k < Int(K):
        s += Float64(x.unsafe_offset(i * Int(K) + k)[])
        k += 1
    var m = s * inv_k
    var v: Float64 = 0.0
    k = 0
    while k < Int(K):
        var df = Float64(x.unsafe_offset(i * Int(K) + k)[]) - m
        v += df * df
        k += 1
    mu.unsafe_offset(i)[] = Float32(m)
    rstd.unsafe_offset(i)[] = Float32(1.0 / sqrt(v * inv_k + eps))


def gemm_kernel(x: Pointer[Float32, MutAnyOrigin],
                w: Pointer[Float32, MutAnyOrigin],
                g: Pointer[Float32, MutAnyOrigin],
                b: Pointer[Float32, MutAnyOrigin],
                mu: Pointer[Float32, MutAnyOrigin],
                r: Pointer[Float32, MutAnyOrigin],
                h: Pointer[Float32, MutAnyOrigin],
                K: Int32, N: Int32, M: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(M) * Int(N):
        var m = t // Int(N)
        var n = t % Int(N)
        var muv = Float64(mu.unsafe_offset(m)[])
        var rv = Float64(r.unsafe_offset(m)[])
        var acc: Float64 = 0.0
        var k: Int = 0
        while k < Int(K):
            var xhat = (Float64(x.unsafe_offset(m * Int(K) + k)[]) - muv) * \
                rv * Float64(g.unsafe_offset(k)[]) + \
                Float64(b.unsafe_offset(k)[])
            acc += xhat * Float64(w.unsafe_offset(k * Int(N) + n)[])
            k += 1
        h.unsafe_offset(t)[] = Float32(acc)


def gelu_kernel(h: Pointer[Float32, MutAnyOrigin],
                bias: Pointer[Float32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                MN: Int32, N: Int32):
    var p = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if p < Int(MN):
        var hv = Float64(h.unsafe_offset(p)[]) + \
            Float64(bias.unsafe_offset(p % Int(N))[])
        o.unsafe_offset(p)[] = Float32(
            hv * 0.5 * (1.0 + erf(hv * 0.7071067811865476)))


def run_case[M: Int, K: Int, N: Int](ctx: DeviceContext, seed: UInt64,
        kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random; 2: offset -1000
    comptime m_n = M
    comptime k_n = K
    comptime n_n = N
    var hx = ctx.enqueue_create_host_buffer[DType.float32](m_n * k_n)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](k_n * n_n)
    var hg = ctx.enqueue_create_host_buffer[DType.float32](k_n)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](k_n)
    var hbias = ctx.enqueue_create_host_buffer[DType.float32](n_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](m_n * n_n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        hx[0] = 1.0
        hx[1] = 3.0
        hx[2] = 2.0
        hx[3] = 2.0
        hw[0] = 1.0
        hw[1] = -1.0
        hw[2] = 0.0
        hw[3] = 2.0
        hg[0] = 1.0
        hg[1] = 1.0
        hb[0] = 0.0
        hb[1] = 0.0
        hbias[0] = 0.0
        hbias[1] = 1.0
    else:
        var off: Float64 = 0.0
        if kind == 2:
            off = -1000.0
        for i in range(m_n * k_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[i] = Float32(Float64((rng_state >> 33) % 2000) / 1000.0 -
                1.0 + off) * 3.0
        for i in range(k_n * n_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hw[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(k_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hg[i] = Float32((rng_state >> 33) % 1000) / 1000.0 + 0.5
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hb[i] = Float32((rng_state >> 33) % 400) / 1000.0 - 0.2
        for i in range(n_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hbias[i] = Float32((rng_state >> 33) % 400) / 1000.0 - 0.2
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](m_n * n_n)
    ctx.synchronize()
    var inv_k = 1.0 / Float64(k_n)
    for m in range(m_n):
        var s: Float64 = 0.0
        for k in range(k_n):
            s += Float64(hx[m * k_n + k])
        var mu = s * inv_k
        var v: Float64 = 0.0
        for k in range(k_n):
            var df = Float64(hx[m * k_n + k]) - mu
            v += df * df
        var rstd = 1.0 / sqrt(v * inv_k + 1e-5)
        for n in range(n_n):
            var acc: Float64 = 0.0
            for k in range(k_n):
                var xhat = (Float64(hx[m * k_n + k]) - mu) * rstd * \
                    Float64(hg[k]) + Float64(hb[k])
                acc += xhat * Float64(hw[k * n_n + n])
            var hv = acc + Float64(hbias[n])
            href[m * n_n + n] = hv * 0.5 * (1.0 + erf(hv * 0.7071067811865476))
    # device path
    var dx = ctx.enqueue_create_buffer[DType.float32](m_n * k_n)
    var dw = ctx.enqueue_create_buffer[DType.float32](k_n * n_n)
    var dg = ctx.enqueue_create_buffer[DType.float32](k_n)
    var db = ctx.enqueue_create_buffer[DType.float32](k_n)
    var dbias = ctx.enqueue_create_buffer[DType.float32](n_n)
    var dmu = ctx.enqueue_create_buffer[DType.float32](m_n)
    var dr = ctx.enqueue_create_buffer[DType.float32](m_n)
    var dh = ctx.enqueue_create_buffer[DType.float32](m_n * n_n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](m_n * n_n)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.enqueue_copy(dst_buf=dg, src_buf=hg)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.enqueue_copy(dst_buf=dbias, src_buf=hbias)
    ctx.synchronize()
    ctx.enqueue_function[stats_kernel](dx, dmu, dr, Int32(k_n),
        Float64(1e-5), grid_dim=m_n, block_dim=1)
    ctx.enqueue_function[gemm_kernel](dx, dw, dg, db, dmu, dr, dh,
        Int32(k_n), Int32(n_n), Int32(m_n), grid_dim=(m_n * n_n + 255) // 256,
        block_dim=256)
    ctx.enqueue_function[gelu_kernel](dh, dbias, do_, Int32(m_n * n_n),
        Int32(n_n), grid_dim=(m_n * n_n + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(m_n * n_n):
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
    print("case M=", m_n, " K=", k_n, " N=", n_n, " kind=", kind,
        " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 2, 2](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[1, 8, 8](ctx, 0x1111111, 1):
        print("FAILED")
        return
    if not run_case[8, 1, 8](ctx, 0x2222222, 1):
        print("FAILED")
        return
    if not run_case[8, 8, 1](ctx, 0x3333333, 1):
        print("FAILED")
        return
    if not run_case[8, 16, 16](ctx, 0x4444444, 2):
        print("FAILED")
        return
    if not run_case[32, 128, 128](ctx, 0x5555555, 1):
        print("FAILED")
        return
    print("fused-layernorm-linear-gelu mojo: all ok")
