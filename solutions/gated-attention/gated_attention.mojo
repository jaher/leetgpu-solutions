# Gated Attention (LeetGPU #147, hard) — Modular Mojo GPU kernels on
# the GB10. Causal MHA with per-head sigmoid gates: G = X@W_g (W_g
# (in, out) — the k,n index order, NOT transposed); head j =
# softmax(Q_j K_j^T/sqrt(dk) + causal) V_j over the j-th column
# block; output_j = head_j ⊙ sigmoid(G_j).
# Kernels (fp64): gate (thread per (m, n) with the k,n W layout),
# attn (thread per (head, q-row), #53 3-pass causal template),
# elementwise mul. fp32 I/O, fp64 accumulation.
# Mojo 1.2.0, max.gpu.
from std.math import exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def gate_kernel(x: Pointer[Float32, MutAnyOrigin],
                w: Pointer[Float32, MutAnyOrigin],
                g: Pointer[Float32, MutAnyOrigin],
                DM: Int32, M: Int32):
    # G[m, n] = Σ_k X[m,k]·W_g[k,n]; sigmoid
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(M) * Int(DM):
        var m = t // Int(DM)
        var n = t % Int(DM)
        var acc: Float32 = 0.0
        var k: Int = 0
        while k < Int(DM):
            acc += Float32(x.unsafe_offset(m * Int(DM) + k)[]) * \
                Float32(w.unsafe_offset(k * Int(DM) + n)[])
            k += 1
        g.unsafe_offset(t)[] = Float32(1.0 / (1.0 + exp(-acc)))


def attn_kernel(q: Pointer[Float32, MutAnyOrigin],
                k: Pointer[Float32, MutAnyOrigin],
                v: Pointer[Float32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                M: Int32, DM: Int32, dk: Int32, H: Int32):
    # thread per (head, q-row): 3-pass causal softmax over keys 0..i
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(H) * Int(M):
        var j = t // Int(M)
        var i = t % Int(M)
        var off = j * Int(dk)
        var scale = 1.0 / sqrt(Float32(dk))
        var mx: Float32 = -1e30
        var n: Int = 0
        while n <= i:
            var acc: Float32 = 0.0
            var e: Int = 0
            while e < Int(dk):
                acc += Float32(q.unsafe_offset(i * Int(DM) + off + e)[]) * \
                    Float32(k.unsafe_offset(n * Int(DM) + off + e)[])
                e += 1
            var sc = acc * scale
            if sc > mx:
                mx = sc
            n += 1
        var z: Float32 = 0.0
        n = 0
        while n <= i:
            var acc: Float32 = 0.0
            var e: Int = 0
            while e < Int(dk):
                acc += Float32(q.unsafe_offset(i * Int(DM) + off + e)[]) * \
                    Float32(k.unsafe_offset(n * Int(DM) + off + e)[])
                e += 1
            z += exp(acc * scale - mx)
            n += 1
        var e2: Int = 0
        while e2 < Int(dk):
            var acc: Float32 = 0.0
            n = 0
            while n <= i:
                var acc2: Float32 = 0.0
                var e: Int = 0
                while e < Int(dk):
                    acc2 += Float32(q.unsafe_offset(i * Int(DM) + off + e)[]) * \
                        Float32(k.unsafe_offset(n * Int(DM) + off + e)[])
                    e += 1
                acc += exp(acc2 * scale - mx) * Float32(
                    v.unsafe_offset(n * Int(DM) + off + e2)[])
                n += 1
            o.unsafe_offset(i * Int(DM) + off + e2)[] = Float32(acc / z)
            e2 += 1


def mul_kernel(h_ptr: Pointer[Float32, MutAnyOrigin],
               g_ptr: Pointer[Float32, MutAnyOrigin],
               o_ptr: Pointer[Float32, MutAnyOrigin], P: Int32):
    var p = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if p < Int(P):
        o_ptr.unsafe_offset(p)[] = h_ptr.unsafe_offset(p)[] * \
            g_ptr.unsafe_offset(p)[]


def run_case[Mn: Int, DM: Int, Hn: Int](ctx: DeviceContext,
        seed: UInt64, kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random
    comptime m_n = Mn
    comptime dm = DM
    comptime h_n = Hn
    comptime dk = dm // h_n
    var hq = ctx.enqueue_create_host_buffer[DType.float32](m_n * dm)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](m_n * dm)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](m_n * dm)
    var hx = ctx.enqueue_create_host_buffer[DType.float32](m_n * dm)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](dm * dm)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](m_n * dm)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        var xvals = [1.0, 0.0, 2.0, 1.0, 0.0, 1.0, 1.0, 2.0,
                     2.0, 1.0, 0.0, 1.0]
        var wvals = [1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0,
                     1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        var qvals = [1.0, 2.0, 0.0, 1.0, 0.0, 1.0, 2.0, 0.0,
                     1.0, 0.0, 1.0, 2.0]
        var kvals = [2.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 2.0,
                     0.0, 2.0, 1.0, 0.0]
        var vvals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                     9.0, 10.0, 11.0, 12.0]
        for i in range(m_n * dm):
            hx[i] = Float32(xvals[i])
            hq[i] = Float32(qvals[i])
            hk[i] = Float32(kvals[i])
            hv[i] = Float32(vvals[i])
        for i in range(dm * dm):
            hw[i] = Float32(wvals[i])
    else:
        for i in range(m_n * dm):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hq[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hk[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hv[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(dm * dm):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hw[i] = Float32((rng_state >> 33) % 500) / 1000.0 - 0.25
    # fp64 host reference
    var rg = ctx.enqueue_create_host_buffer[DType.float64](m_n * dm)
    var rhead = ctx.enqueue_create_host_buffer[DType.float64](m_n * dm)
    var rref = ctx.enqueue_create_host_buffer[DType.float64](m_n * dm)
    ctx.synchronize()
    for m in range(m_n):
        for n in range(dm):
            var acc: Float64 = 0.0
            for k in range(dm):
                acc += Float64(hx[m * dm + k]) * Float64(hw[k * dm + n])
            rg[m * dm + n] = 1.0 / (1.0 + exp(-acc))
    var scale = 1.0 / Float64(dk) ** 0.5
    for j in range(h_n):
        for i in range(m_n):
            var off = j * dk
            var mx: Float64 = -1e30
            for n in range(i + 1):
                var acc: Float64 = 0.0
                for e in range(dk):
                    acc += Float64(hq[i * dm + off + e]) * \
                        Float64(hk[n * dm + off + e])
                var sc = acc * scale
                if sc > mx:
                    mx = sc
            var z: Float64 = 0.0
            for n in range(i + 1):
                var acc: Float64 = 0.0
                for e in range(dk):
                    acc += Float64(hq[i * dm + off + e]) * \
                        Float64(hk[n * dm + off + e])
                z += exp(acc * scale - mx)
            for e in range(dk):
                var acc: Float64 = 0.0
                for n in range(i + 1):
                    var acc2: Float64 = 0.0
                    for e2 in range(dk):
                        acc2 += Float64(hq[i * dm + off + e2]) * \
                            Float64(hk[n * dm + off + e2])
                    acc += exp(acc2 * scale - mx) * Float64(
                        hv[n * dm + off + e])
                rhead[i * dm + off + e] = acc / z
    for i in range(m_n * dm):
        rref[i] = rhead[i] * rg[i]
    # device path
    var dq = ctx.enqueue_create_buffer[DType.float32](m_n * dm)
    var dkv = ctx.enqueue_create_buffer[DType.float32](m_n * dm)
    var dvv = ctx.enqueue_create_buffer[DType.float32](m_n * dm)
    var dx = ctx.enqueue_create_buffer[DType.float32](m_n * dm)
    var dw = ctx.enqueue_create_buffer[DType.float32](dm * dm)
    var do_ = ctx.enqueue_create_buffer[DType.float32](m_n * dm)
    var dg = ctx.enqueue_create_buffer[DType.float32](m_n * dm)
    var dh = ctx.enqueue_create_buffer[DType.float32](m_n * dm)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dkv, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dvv, src_buf=hv)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.synchronize()
    ctx.enqueue_function[gate_kernel](dx, dw, dg, Int32(dm), Int32(m_n),
        grid_dim=(m_n * dm + 255) // 256, block_dim=256)
    ctx.enqueue_function[attn_kernel](dq, dkv, dvv, dh, Int32(m_n),
        Int32(dm), Int32(dk), Int32(h_n), grid_dim=(h_n * m_n + 255) // 256,
        block_dim=256)
    ctx.enqueue_function[mul_kernel](dh, dg, do_, Int32(m_n * dm),
        grid_dim=(m_n * dm + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(m_n * dm):
        var got = Float64(ho[i])
        var want = rref[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 2e-3 + 2e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case M=", m_n, " dm=", dm, " h=", h_n, " kind=", kind,
        " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[3, 4, 2](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[1, 8, 2](ctx, 0x1111111, 1):
        print("FAILED")
        return
    if not run_case[4, 4, 4](ctx, 0x2222222, 1):
        print("FAILED")
        return
    if not run_case[8, 16, 1](ctx, 0x3333333, 1):
        print("FAILED")
        return
    if not run_case[64, 128, 8](ctx, 0x4444444, 1):
        print("FAILED")
        return
    print("gated-attention mojo: all ok")
