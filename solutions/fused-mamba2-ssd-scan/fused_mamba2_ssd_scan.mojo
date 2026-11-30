# Fused Mamba-2 SSD Scan (LeetGPU #154, hard) — Modular Mojo GPU
# kernels on the GB10. The state elements S[p, s] are independent
# scalar recurrences (decay, then += delta * x[p] * B[s]), so the scan
# parallelizes per (b, h, p, s) with NO cross-thread state:
#   scan_kernel: thread per (b, h, p, s) walks t = 0..seq_len-1
#     (stable softplus of dt + dt_bias, decay = exp(A*delta), rank-1
#     update) and writes the FULL state trajectory to scratch
#     S[b, t, h, p, s] (fp64).
#   readout_kernel: thread per (b, t, h, p) dots the scratch row with
#     C_t (fp64 fold over s), adds D[h]*x[p], gates by silu(z).
# Head h reads group g = h // (H/G). fp32 I/O, fp64 accumulation.
# Mojo 1.2.0, max.gpu.
from std.math import exp, log
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def scan_kernel(x: Pointer[Float32, MutAnyOrigin],
                dt: Pointer[Float32, MutAnyOrigin],
                dtb: Pointer[Float32, MutAnyOrigin],
                A: Pointer[Float32, MutAnyOrigin],
                B: Pointer[Float32, MutAnyOrigin],
                S: Pointer[Float64, MutAnyOrigin],
                Bt: Int32, seq: Int32, H: Int32, P: Int32, G: Int32,
                N: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(Bt) * Int(H) * Int(P) * Int(N):
        var s = t % Int(N)
        var p = (t // Int(N)) % Int(P)
        var h = (t // (Int(N) * Int(P))) % Int(H)
        var b = t // (Int(N) * Int(P) * Int(H))
        var av = Float64(A.unsafe_offset(h)[])
        var dtbv = Float64(dtb.unsafe_offset(h)[])
        var st: Float64 = 0.0
        var tt: Int = 0
        while tt < Int(seq):
            var u = Float64(dt.unsafe_offset(
                (b * Int(seq) + tt) * Int(H) + h)[]) + dtbv
            var au = u if u >= 0 else -u
            var delta = (u if u > 0 else 0.0) + log(1.0 + exp(-au))
            var decay = exp(av * delta)
            st *= decay
            var xv = Float64(x.unsafe_offset(
                ((b * Int(seq) + tt) * Int(H) + h) * Int(P) + p)[])
            var bv = Float64(B.unsafe_offset(
                ((b * Int(seq) + tt) * Int(G) + h // (Int(H) // Int(G))) *
                Int(N) + s)[])
            st += delta * xv * bv
            S.unsafe_offset(
                (((b * Int(seq) + tt) * Int(H) + h) * Int(P) + p) *
                Int(N) + s)[] = st
            tt += 1


def readout_kernel(x: Pointer[Float32, MutAnyOrigin],
                   C: Pointer[Float32, MutAnyOrigin],
                   D: Pointer[Float32, MutAnyOrigin],
                   z: Pointer[Float32, MutAnyOrigin],
                   S: Pointer[Float64, MutAnyOrigin],
                   y: Pointer[Float32, MutAnyOrigin],
                   Bt: Int32, seq: Int32, H: Int32, P: Int32, G: Int32,
                   N: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(Bt) * Int(seq) * Int(H) * Int(P):
        var p = t % Int(P)
        var h = (t // Int(P)) % Int(H)
        var tt = (t // (Int(P) * Int(H))) % Int(seq)
        var b = t // (Int(P) * Int(H) * Int(seq))
        var g = h // (Int(H) // Int(G))
        var acc2: Float64 = 0.0
        var s: Int = 0
        while s < Int(N):
            acc2 += S.unsafe_offset(
                (((b * Int(seq) + tt) * Int(H) + h) * Int(P) + p) *
                Int(N) + s)[] * Float64(C.unsafe_offset(
                    ((b * Int(seq) + tt) * Int(G) + g) * Int(N) + s)[])
            s += 1
        var xv = Float64(x.unsafe_offset(
            ((b * Int(seq) + tt) * Int(H) + h) * Int(P) + p)[])
        var zv = Float64(z.unsafe_offset(
            ((b * Int(seq) + tt) * Int(H) + h) * Int(P) + p)[])
        var silu = zv / (1.0 + exp(-zv))
        y.unsafe_offset(
            ((b * Int(seq) + tt) * Int(H) + h) * Int(P) + p)[] = \
            Float32((acc2 + Float64(D.unsafe_offset(h)[]) * xv) * silu)


def run_case[B: Int, SEQ: Int, H: Int, P: Int, G: Int, N: Int](
        ctx: DeviceContext, seed: UInt64, kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random; 2: dt-extreme
    comptime b_n = B
    comptime seq_n = SEQ
    comptime h_n = H
    comptime p_n = P
    comptime g_n = G
    comptime n_n = N
    var hx = ctx.enqueue_create_host_buffer[DType.float32](
        b_n * seq_n * h_n * p_n)
    var hdt = ctx.enqueue_create_host_buffer[DType.float32](
        b_n * seq_n * h_n)
    var hdtb = ctx.enqueue_create_host_buffer[DType.float32](h_n)
    var hA = ctx.enqueue_create_host_buffer[DType.float32](h_n)
    var hB = ctx.enqueue_create_host_buffer[DType.float32](
        b_n * seq_n * g_n * n_n)
    var hC = ctx.enqueue_create_host_buffer[DType.float32](
        b_n * seq_n * g_n * n_n)
    var hD = ctx.enqueue_create_host_buffer[DType.float32](h_n)
    var hz = ctx.enqueue_create_host_buffer[DType.float32](
        b_n * seq_n * h_n * p_n)
    var hy = ctx.enqueue_create_host_buffer[DType.float32](
        b_n * seq_n * h_n * p_n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        # statement example: b=1 seq=3 H=1 P=2 G=1 N=2
        var xv = [1.0, 2.0, 0.0, -1.0, 2.0, 0.0]
        var bv = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        var cv = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
        for i in range(6):
            hx[i] = Float32(xv[i])
            hB[i] = Float32(bv[i])
            hC[i] = Float32(cv[i])
            hz[i] = 1.0
        for t in range(3):
            hdt[t] = 0.0
        hdtb[0] = 0.0
        hA[0] = -1.0
        hD[0] = 0.5
    else:
        for i in range(b_n * seq_n * h_n * p_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hz[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(b_n * seq_n * h_n):
            if kind == 2:
                hdt[i] = 30.0
            else:
                rng_state = rng_state * 6364136223846793005 + 1442695040888963407
                hdt[i] = Float32((rng_state >> 33) % 10000) / 1000.0 - 5.0
        for i in range(h_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hdtb[i] = Float32((rng_state >> 33) % 10000) / 1000.0 - 5.0
            if kind == 2:
                hA[i] = Float32(16.0 if i == 0 else 0.01) * -1.0
            else:
                hA[i] = Float32(-(0.1 + Float64(
                    (rng_state >> 33) % 1590) / 1000.0))
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hD[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(b_n * seq_n * g_n * n_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hB[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hC[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](
        b_n * seq_n * h_n * p_n)
    var Sref = ctx.enqueue_create_host_buffer[DType.float64](
        p_n * n_n)
    ctx.synchronize()
    for b in range(b_n):
        for h in range(h_n):
            var gq = h // (h_n // g_n)
            for i in range(p_n * n_n):
                Sref[i] = 0.0
            for tt in range(seq_n):
                var u = Float64(hdt[(b * seq_n + tt) * h_n + h]) + \
                    Float64(hdtb[h])
                var au = u if u >= 0 else -u
                var delta = (u if u > 0 else 0.0) + log(1.0 + exp(-au))
                var decay = exp(Float64(hA[h]) * delta)
                for p in range(p_n):
                    for s in range(n_n):
                        Sref[p * n_n + s] *= decay
                for p in range(p_n):
                    var xv = Float64(hx[
                        ((b * seq_n + tt) * h_n + h) * p_n + p])
                    for s in range(n_n):
                        Sref[p * n_n + s] += delta * xv * Float64(hB[
                            ((b * seq_n + tt) * g_n + gq) * n_n + s])
                for p in range(p_n):
                    var acc: Float64 = 0.0
                    for s in range(n_n):
                        acc += Sref[p * n_n + s] * Float64(hC[
                            ((b * seq_n + tt) * g_n + gq) * n_n + s])
                    var xv = Float64(hx[
                        ((b * seq_n + tt) * h_n + h) * p_n + p])
                    var zv = Float64(hz[
                        ((b * seq_n + tt) * h_n + h) * p_n + p])
                    var silu = zv / (1.0 + exp(-zv))
                    href[((b * seq_n + tt) * h_n + h) * p_n + p] = \
                        (acc + Float64(hD[h]) * xv) * silu
    # device path
    var dx = ctx.enqueue_create_buffer[DType.float32](
        b_n * seq_n * h_n * p_n)
    var ddt = ctx.enqueue_create_buffer[DType.float32](b_n * seq_n * h_n)
    var ddtb = ctx.enqueue_create_buffer[DType.float32](h_n)
    var dA = ctx.enqueue_create_buffer[DType.float32](h_n)
    var dB = ctx.enqueue_create_buffer[DType.float32](
        b_n * seq_n * g_n * n_n)
    var dC = ctx.enqueue_create_buffer[DType.float32](
        b_n * seq_n * g_n * n_n)
    var dD = ctx.enqueue_create_buffer[DType.float32](h_n)
    var dz = ctx.enqueue_create_buffer[DType.float32](
        b_n * seq_n * h_n * p_n)
    var dy = ctx.enqueue_create_buffer[DType.float32](
        b_n * seq_n * h_n * p_n)
    var dS = ctx.enqueue_create_buffer[DType.float64](
        b_n * seq_n * h_n * p_n * n_n)
    var hzero = ctx.enqueue_create_host_buffer[DType.float32](
        b_n * seq_n * h_n * p_n)
    ctx.synchronize()
    for i in range(b_n * seq_n * h_n * p_n):
        hzero[i] = 0.0
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=ddt, src_buf=hdt)
    ctx.enqueue_copy(dst_buf=ddtb, src_buf=hdtb)
    ctx.enqueue_copy(dst_buf=dA, src_buf=hA)
    ctx.enqueue_copy(dst_buf=dB, src_buf=hB)
    ctx.enqueue_copy(dst_buf=dC, src_buf=hC)
    ctx.enqueue_copy(dst_buf=dD, src_buf=hD)
    ctx.enqueue_copy(dst_buf=dz, src_buf=hz)
    ctx.enqueue_copy(dst_buf=dy, src_buf=hzero)
    ctx.synchronize()
    var tscan = b_n * seq_n * h_n * p_n * n_n
    ctx.enqueue_function[scan_kernel](dx, ddt, ddtb, dA, dB, dS,
        Int32(b_n), Int32(seq_n), Int32(h_n), Int32(p_n), Int32(g_n),
        Int32(n_n),
        grid_dim=(tscan + 255) // 256, block_dim=256)
    var tro = b_n * seq_n * h_n * p_n
    ctx.enqueue_function[readout_kernel](dx, dC, dD, dz, dS, dy,
        Int32(b_n), Int32(seq_n), Int32(h_n), Int32(p_n), Int32(g_n),
        Int32(n_n),
        grid_dim=(tro + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=hy, src_buf=dy)
    ctx.synchronize()
    var bad = 0
    for i in range(b_n * seq_n * h_n * p_n):
        var got = Float64(hy[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 2e-3 + 2e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case b=", b_n, " seq=", seq_n, " H=", h_n, " P=", p_n,
        " G=", g_n, " N=", n_n, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    # statement example
    if not run_case[1, 3, 1, 2, 1, 2](ctx, 0, 0):
        print("FAILED")
        return
    # tiny multi-head
    if not run_case[2, 5, 4, 3, 2, 4](ctx, 0x154154154, 1):
        print("FAILED")
        return
    # dt-extreme
    if not run_case[1, 4, 2, 2, 1, 2](ctx, 0x254254254, 2):
        print("FAILED")
        return
    # moderate
    if not run_case[2, 64, 8, 16, 2, 32](ctx, 0x354354354, 1):
        print("FAILED")
        return
    # perf-like (scaled)
    if not run_case[2, 128, 16, 32, 4, 64](ctx, 0x454454454, 1):
        print("FAILED")
        return
    print("fused-mamba2-ssd-scan mojo: all ok")
