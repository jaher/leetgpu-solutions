# Muon Optimizer (LeetGPU #151, medium) — Modular Mojo GPU kernels on
# the GB10. One Muon update direction: V = momentum*Buf + G;
# X0 = V/(||V||F + 1e-7); 5 Newton-Schulz steps (a=3.4445, b=-4.7750,
# c=2.0315) on the orientation with the smaller leading dim (Gram
# A = X X^T is (R, R), R = min(M, N)); output = X·sqrt(max(M, N)).
# Simplest correct structure for the harness shapes: run the NS
# iteration on the (M, N) orientation DIRECTLY (A = X X^T is (M, M))
# — the transposed variant is an allowed equivalence, not a
# requirement, and the reference runs the literal form.
# Kernels (fp64): prep (V flat), norm (single thread), scale,
# gemm (A = X X^T with a trans flag; A2; BX), ns_b/ns_x axpys,
# finalize (scale + fp32 store).
# Mojo 1.2.0, max.gpu.
from std.math import sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def prep_kernel(g: Pointer[Float32, MutAnyOrigin],
                buf: Pointer[Float32, MutAnyOrigin],
                x: Pointer[Float32, MutAnyOrigin],
                mom: Float32, P: Int32):
    var p = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if p < Int(P):
        x.unsafe_offset(p)[] = mom * Float32(buf.unsafe_offset(p)[]) + \
            Float32(g.unsafe_offset(p)[])


def norm_kernel(x: Pointer[Float32, MutAnyOrigin],
                nrm: Pointer[Float32, MutAnyOrigin], P: Int32):
    var dummy = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if dummy == 0:
        var acc: Float32 = 0.0
        var p: Int = 0
        while p < Int(P):
            var xv = x.unsafe_offset(p)[]
            acc += xv * xv
            p += 1
        nrm.unsafe_offset(0)[] = sqrt(acc)


def scale_kernel(x: Pointer[Float32, MutAnyOrigin],
                 nrm: Pointer[Float32, MutAnyOrigin], P: Int32):
    var p = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if p < Int(P):
        x.unsafe_offset(p)[] /= nrm.unsafe_offset(0)[] + 1e-7


def gemm_kernel(a: Pointer[Float32, MutAnyOrigin],
                b: Pointer[Float32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                M: Int32, K: Int32, N: Int32, trans_b: Int32):
    # o[m, n] = Σ_k a[m,k]·b[k,n] (trans_b=0) or Σ_k a[m,k]·b[n,k] (=1)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(M) * Int(N):
        var m = t // Int(N)
        var n = t % Int(N)
        var acc: Float32 = 0.0
        var k: Int = 0
        while k < Int(K):
            var av = a.unsafe_offset(m * Int(K) + k)[]
            var bv: Float32
            if trans_b == 1:
                bv = b.unsafe_offset(n * Int(K) + k)[]
            else:
                bv = b.unsafe_offset(k * Int(N) + n)[]
            acc += av * bv
            k += 1
        o.unsafe_offset(t)[] = acc


def ns_b_kernel(a: Pointer[Float32, MutAnyOrigin],
                a2: Pointer[Float32, MutAnyOrigin],
                b: Pointer[Float32, MutAnyOrigin], P: Int32):
    # B = b*A + c*A2
    var p = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if p < Int(P):
        b.unsafe_offset(p)[] = -4.7750 * a.unsafe_offset(p)[] + \
            2.0315 * a2.unsafe_offset(p)[]


def ns_x_kernel(x: Pointer[Float32, MutAnyOrigin],
                bx: Pointer[Float32, MutAnyOrigin], P: Int32):
    # X = a*X + BX
    var p = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if p < Int(P):
        x.unsafe_offset(p)[] = 3.4445 * x.unsafe_offset(p)[] + \
            bx.unsafe_offset(p)[]


def finalize_kernel(x: Pointer[Float32, MutAnyOrigin],
                    o: Pointer[Float32, MutAnyOrigin],
                    P: Int32, sc: Float32):
    var p = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if p < Int(P):
        o.unsafe_offset(p)[] = Float32(x.unsafe_offset(p)[] * sc)


def run_case[M: Int, N: Int](ctx: DeviceContext, seed: UInt64,
        mom: Float64) raises -> Bool:
    comptime m_n = M
    comptime n_n = N
    var hg = ctx.enqueue_create_host_buffer[DType.float32](m_n * n_n)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](m_n * n_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](m_n * n_n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if seed == 0:
        hg[0] = 0.5
        hg[1] = -1.0
        hg[2] = 2.0
        hg[3] = 1.0
        hg[4] = 0.0
        hg[5] = -0.5
        hb[0] = 0.1
        hb[1] = 0.2
        hb[2] = 0.0
        hb[3] = -0.3
        hb[4] = 0.4
        hb[5] = 0.1
    else:
        for i in range(m_n * n_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hg[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hb[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference (literal 5-step NS on (M, N))
    var rX = ctx.enqueue_create_host_buffer[DType.float64](m_n * n_n)
    var rA = ctx.enqueue_create_host_buffer[DType.float64](m_n * m_n)
    var rA2 = ctx.enqueue_create_host_buffer[DType.float64](m_n * m_n)
    var rB = ctx.enqueue_create_host_buffer[DType.float64](m_n * m_n)
    var rBX = ctx.enqueue_create_host_buffer[DType.float64](m_n * n_n)
    ctx.synchronize()
    var nrm: Float64 = 0.0
    for p in range(m_n * n_n):
        rX[p] = mom * Float64(hb[p]) + Float64(hg[p])
        nrm += rX[p] * rX[p]
    nrm = nrm ** 0.5
    for p in range(m_n * n_n):
        rX[p] /= nrm + 1e-7
    for step in range(5):
        for m in range(m_n):
            for n in range(m_n):
                var acc: Float64 = 0.0
                for k in range(n_n):
                    acc += rX[m * n_n + k] * rX[n * n_n + k]
                rA[m * m_n + n] = acc
        for m in range(m_n):
            for n in range(m_n):
                var acc: Float64 = 0.0
                for k in range(m_n):
                    acc += rA[m * m_n + k] * rA[k * m_n + n]
                rA2[m * m_n + n] = acc
        for p in range(m_n * m_n):
            rB[p] = -4.7750 * rA[p] + 2.0315 * rA2[p]
        for m in range(m_n):
            for n in range(n_n):
                var acc: Float64 = 0.0
                for k in range(m_n):
                    acc += rB[m * m_n + k] * rX[k * n_n + n]
                rBX[m * n_n + n] = acc
        for p in range(m_n * n_n):
            rX[p] = 3.4445 * rX[p] + rBX[p]
    var sc = (Float64(m_n if m_n > n_n else n_n)) ** 0.5
    # device path
    var dg = ctx.enqueue_create_buffer[DType.float32](m_n * n_n)
    var db = ctx.enqueue_create_buffer[DType.float32](m_n * n_n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](m_n * n_n)
    var dX = ctx.enqueue_create_buffer[DType.float32](m_n * n_n)
    var dn = ctx.enqueue_create_buffer[DType.float32](1)
    var dA = ctx.enqueue_create_buffer[DType.float32](m_n * m_n)
    var dA2 = ctx.enqueue_create_buffer[DType.float32](m_n * m_n)
    var dB = ctx.enqueue_create_buffer[DType.float32](m_n * m_n)
    var dBX = ctx.enqueue_create_buffer[DType.float32](m_n * n_n)
    var hzero = ctx.enqueue_create_host_buffer[DType.float32](1)
    ctx.synchronize()
    hzero[0] = 0.0
    ctx.enqueue_copy(dst_buf=dg, src_buf=hg)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.enqueue_copy(dst_buf=dn, src_buf=hzero)
    ctx.synchronize()
    var P = m_n * n_n
    ctx.enqueue_function[prep_kernel](dg, db, dX, Float32(mom), Int32(P),
        grid_dim=(P + 255) // 256, block_dim=256)
    ctx.enqueue_function[norm_kernel](dX, dn, Int32(P), grid_dim=1,
        block_dim=1)
    ctx.enqueue_function[scale_kernel](dX, dn, Int32(P),
        grid_dim=(P + 255) // 256, block_dim=256)
    var step: Int = 0
    while step < 5:
        ctx.enqueue_function[gemm_kernel](dX, dX, dA, Int32(m_n),
            Int32(n_n), Int32(m_n), Int32(1),
            grid_dim=(m_n * m_n + 255) // 256, block_dim=256)
        ctx.enqueue_function[gemm_kernel](dA, dA, dA2, Int32(m_n),
            Int32(m_n), Int32(m_n), Int32(0),
            grid_dim=(m_n * m_n + 255) // 256, block_dim=256)
        ctx.enqueue_function[ns_b_kernel](dA, dA2, dB, Int32(m_n * m_n),
            grid_dim=(m_n * m_n + 255) // 256, block_dim=256)
        ctx.enqueue_function[gemm_kernel](dB, dX, dBX, Int32(m_n),
            Int32(m_n), Int32(n_n), Int32(0),
            grid_dim=(P + 255) // 256, block_dim=256)
        ctx.enqueue_function[ns_x_kernel](dX, dBX, Int32(P),
            grid_dim=(P + 255) // 256, block_dim=256)
        step += 1
    ctx.enqueue_function[finalize_kernel](dX, do_, Int32(P), Float32(sc),
        grid_dim=(P + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for p in range(m_n * n_n):
        var got = Float64(ho[p])
        var want = rX[p] * sc
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 2e-3 + 2e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", p, "] got ", got, " want ", want)
    print("case M=", m_n, " N=", n_n, " mom=", mom, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 3](ctx, 0, 0.9):
        print("FAILED")
        return
    if not run_case[2, 3](ctx, 0x1111111, 0.0):
        print("FAILED")
        return
    if not run_case[4, 4](ctx, 0x2222222, 0.5):
        print("FAILED")
        return
    if not run_case[8, 3](ctx, 0x3333333, 0.9):
        print("FAILED")
        return
    if not run_case[3, 8](ctx, 0x4444444, 0.9):
        print("FAILED")
        return
    if not run_case[1, 6](ctx, 0x5555555, 0.5):
        print("FAILED")
        return
    if not run_case[6, 1](ctx, 0x6666666, 0.5):
        print("FAILED")
        return
    if not run_case[32, 24](ctx, 0x7777777, 0.95):
        print("FAILED")
        return
    print("muon-optimizer mojo: all ok")
