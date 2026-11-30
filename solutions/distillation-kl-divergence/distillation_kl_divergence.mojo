# Distillation KL Divergence (LeetGPU #150, medium) — Modular Mojo
# GPU kernels on the GB10. One thread per row, four passes over V
# (fp64, stable): row maxes of a/b, LSE_a/LSE_b (shifted exp), then
# kl = Σ p(a − b) + LSE_b − LSE_a. V ≤ 262144 per row is serial in
# the thread — fine for self-check shapes (V ≤ 512); the CUDA
# reference uses block-parallel reductions for the perf shape.
# fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from std.math import exp, log
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def kl_kernel(t: Pointer[Float32, MutAnyOrigin],
              s: Pointer[Float32, MutAnyOrigin],
              o: Pointer[Float32, MutAnyOrigin],
              V: Int32, T: Float32):
    var i = Int(block_idx.x)
    var inv_t = 1.0 / T
    var m_a: Float32 = -1e30
    var m_b: Float32 = -1e30
    var v: Int = 0
    while v < Int(V):
        var av = Float32(t.unsafe_offset(i * Int(V) + v)[]) * inv_t
        var bv = Float32(s.unsafe_offset(i * Int(V) + v)[]) * inv_t
        if av > m_a:
            m_a = av
        if bv > m_b:
            m_b = bv
        v += 1
    var za: Float32 = 0.0
    var zb: Float32 = 0.0
    v = 0
    while v < Int(V):
        var av = Float32(t.unsafe_offset(i * Int(V) + v)[]) * inv_t
        var bv = Float32(s.unsafe_offset(i * Int(V) + v)[]) * inv_t
        za += exp(av - m_a)
        zb += exp(bv - m_b)
        v += 1
    var lse_a = m_a + log(za)
    var lse_b = m_b + log(zb)
    var kl: Float32 = 0.0
    v = 0
    while v < Int(V):
        var av = Float32(t.unsafe_offset(i * Int(V) + v)[]) * inv_t
        var bv = Float32(s.unsafe_offset(i * Int(V) + v)[]) * inv_t
        var p = exp(av - lse_a)
        kl += p * (av - bv)
        v += 1
    kl += lse_b - lse_a
    o.unsafe_offset(i)[] = Float32(kl)


def run_case[N: Int, V: Int](ctx: DeviceContext, T: Float64,
        kind: Int) raises -> Bool:
    # kind 0: statement examples (both T); 1: random; 2: extremes;
    # 3: identical
    comptime n = N
    comptime v_n = V
    var ht = ctx.enqueue_create_host_buffer[DType.float32](n * v_n)
    var hs = ctx.enqueue_create_host_buffer[DType.float32](n * v_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x150150150
    if kind == 0:
        ht[0] = 1.0
        ht[1] = 2.0
        ht[2] = 3.0
        ht[3] = 0.0
        ht[4] = 0.0
        ht[5] = 0.0
        hs[0] = 3.0
        hs[1] = 2.0
        hs[2] = 1.0
        hs[3] = 0.0
        hs[4] = 0.0
        hs[5] = 0.0
    elif kind == 2:
        # row 0: teacher [−500, 500, 0], student [500, −500, 0]; row 1
        # swapped
        ht[0] = -500.0
        ht[1] = 500.0
        ht[2] = 0.0
        ht[3] = 500.0
        ht[4] = -500.0
        ht[5] = 0.0
        hs[0] = 500.0
        hs[1] = -500.0
        hs[2] = 0.0
        hs[3] = -500.0
        hs[4] = 500.0
        hs[5] = 0.0
    elif kind == 3:
        for i in range(n * v_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var x = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            ht[i] = x
            hs[i] = x
    else:
        for i in range(n * v_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            ht[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hs[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](n)
    ctx.synchronize()
    var inv_t = 1.0 / T
    for i in range(n):
        var m_a: Float64 = -1e30
        var m_b: Float64 = -1e30
        for v in range(v_n):
            var av = Float64(ht[i * v_n + v]) * inv_t
            var bv = Float64(hs[i * v_n + v]) * inv_t
            if av > m_a:
                m_a = av
            if bv > m_b:
                m_b = bv
        var za: Float64 = 0.0
        var zb: Float64 = 0.0
        for v in range(v_n):
            za += exp(Float64(ht[i * v_n + v]) * inv_t - m_a)
            zb += exp(Float64(hs[i * v_n + v]) * inv_t - m_b)
        var lse_a = m_a + log(za)
        var lse_b = m_b + log(zb)
        var kl: Float64 = 0.0
        for v in range(v_n):
            var av = Float64(ht[i * v_n + v]) * inv_t
            var bv = Float64(hs[i * v_n + v]) * inv_t
            kl += exp(av - lse_a) * (av - bv)
        href[i] = kl + lse_b - lse_a
    # device path
    var dt = ctx.enqueue_create_buffer[DType.float32](n * v_n)
    var ds = ctx.enqueue_create_buffer[DType.float32](n * v_n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=dt, src_buf=ht)
    ctx.enqueue_copy(dst_buf=ds, src_buf=hs)
    ctx.synchronize()
    ctx.enqueue_function[kl_kernel](dt, ds, do_, Int32(v_n), Float32(T),
        grid_dim=n, block_dim=1)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(n):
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
    print("case N=", n, " V=", v_n, " T=", T, " kind=", kind,
        " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 3](ctx, 1.0, 0):
        print("FAILED")
        return
    if not run_case[2, 3](ctx, 2.0, 0):
        print("FAILED")
        return
    if not run_case[1, 1](ctx, 1.0, 1):
        print("FAILED")
        return
    if not run_case[8, 32](ctx, 2.0, 1):
        print("FAILED")
        return
    if not run_case[2, 3](ctx, 1.0, 2):
        print("FAILED")
        return
    if not run_case[8, 32](ctx, 0.5, 3):
        print("FAILED")
        return
    if not run_case[8, 32](ctx, 10.0, 1):
        print("FAILED")
        return
    print("distillation-kl-divergence mojo: all ok")
