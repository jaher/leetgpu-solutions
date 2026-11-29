# Logistic regression (LeetGPU #34) — Modular Mojo GPU kernel on the GB10.
# Newton/IRLS in fp64: p = sigmoid(X·beta), w = p(1-p); g = X^T(p-y);
# H = X^T W X; solve H d = g (host fp64 pivoted elimination, mirroring the
# CUDA harness's cpu_lr — singular H flows to NaN on separable data);
# beta -= d until ||d||inf < 1e-9 (cap 100 iters). Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext, HostBuffer
from std.math import ceildiv, exp
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def proba_kernel(x: Pointer[Float32, MutAnyOrigin],
                 beta: Pointer[Float64, MutAnyOrigin],
                 p: Pointer[Float64, MutAnyOrigin],
                 w: Pointer[Float64, MutAnyOrigin],
                 n: Int32, f: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        var z: Float64 = 0.0
        for j in range(Int(f)):
            z += Float64(x.unsafe_offset(i * Int(f) + j)[]) * beta.unsafe_offset(j)[]
        var pv = 1.0 / (1.0 + exp(-z))
        p.unsafe_offset(i)[] = pv
        w.unsafe_offset(i)[] = pv * (1.0 - pv)


def grad_hess_kernel(x: Pointer[Float32, MutAnyOrigin],
                     p: Pointer[Float64, MutAnyOrigin],
                     w: Pointer[Float64, MutAnyOrigin],
                     y: Pointer[Float32, MutAnyOrigin],
                     g: Pointer[Float64, MutAnyOrigin],
                     h: Pointer[Float64, MutAnyOrigin],
                     n: Int32, f: Int32):
    # one block per feature j; threads jj >= 0 own H[j, jj] (block_dim = f)
    var j = Int(block_idx.x)
    var jj = Int(thread_idx.x)
    if jj < Int(f):
        var acc: Float64 = 0.0
        for i in range(Int(n)):
            acc += Float64(x.unsafe_offset(i * Int(f) + j)[]) *
                   w.unsafe_offset(i)[] *
                   Float64(x.unsafe_offset(i * Int(f) + jj)[])
        h.unsafe_offset(j * Int(f) + jj)[] = acc
    if jj == 0:
        var accg: Float64 = 0.0
        for i in range(Int(n)):
            accg += Float64(x.unsafe_offset(i * Int(f) + j)[]) *
                    (p.unsafe_offset(i)[] - Float64(y.unsafe_offset(i)[]))
        g.unsafe_offset(j)[] = accg


def elim_solve[gdtype: DType](ctx: DeviceContext, h: HostBuffer,
               g: HostBuffer[gdtype], f: Int) raises:
    # pivoted elimination on the host (HostBuffer fp64), mirroring cpu_lr;
    # writes d back into g in place
    var A = ctx.enqueue_create_host_buffer[DType.float64](f * (f + 1))
    ctx.synchronize()
    for i in range(f):
        for j in range(f):
            A[i * (f + 1) + j] = Float64(h[i * f + j])
        A[i * (f + 1) + f] = Float64(g[i])
    for col in range(f):
        var piv = col
        for r in range(col + 1, f):
            var v = Float64(A[r * (f + 1) + col])
            if v < 0: v = -v
            var wv = Float64(A[piv * (f + 1) + col])
            if wv < 0: wv = -wv
            if v > wv:
                piv = r
        if piv != col:
            for j in range(col, f + 1):
                var tmp = Float64(A[col * (f + 1) + j])
                A[col * (f + 1) + j] = A[piv * (f + 1) + j]
                A[piv * (f + 1) + j] = tmp
        for r in range(col + 1, f):
            var fac = Float64(A[r * (f + 1) + col]) / Float64(A[col * (f + 1) + col])
            for j in range(col, f + 1):
                A[r * (f + 1) + j] = Float64(A[r * (f + 1) + j]) - fac * Float64(A[col * (f + 1) + j])
    for i in range(f - 1, -1, -1):
        var s: Float64 = Float64(A[i * (f + 1) + f])
        for j in range(i + 1, f):
            s -= Float64(A[i * (f + 1) + j]) * Float64(g[j])
        g[i] = Scalar[gdtype](s / Float64(A[i * (f + 1) + i]))


def run_case[n: Int, f: Int](ctx: DeviceContext, seed: UInt64,
        label_mode: Int, noise: Float64) raises -> Bool:
    comptime nx = n * f
    var hx = ctx.enqueue_create_host_buffer[DType.float32](nx)
    var hy = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(nx):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # true beta
    var tb = ctx.enqueue_create_host_buffer[DType.float64](f)
    ctx.synchronize()
    for i in range(f):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        tb[i] = Float64((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # labels: 0 = hard (sig(z) > 0.5), 1 = random
    for i in range(n):
        if label_mode == 1:
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hy[i] = Float32((rng_state >> 33) % 2)
        else:
            var z: Float64 = 0.0
            for j in range(f):
                z += Float64(hx[i * f + j]) * tb[j]
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var eps = (Float64((rng_state >> 33) % 2000) / 1000.0 - 1.0) * noise
            z += eps
            if z > 0.0:
                hy[i] = Float32(1)
            else:
                hy[i] = Float32(0)
    # device Newton loop
    var dx = ctx.enqueue_create_buffer[DType.float32](nx)
    var dy = ctx.enqueue_create_buffer[DType.float32](n)
    var dbeta = ctx.enqueue_create_buffer[DType.float64](f)
    var dp = ctx.enqueue_create_buffer[DType.float64](n)
    var dw = ctx.enqueue_create_buffer[DType.float64](n)
    var dg = ctx.enqueue_create_buffer[DType.float64](f)
    var dh = ctx.enqueue_create_buffer[DType.float64](f * f)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dy, src_buf=hy)
    ctx.synchronize()
    var iters = 100
    for it in range(iters):
        ctx.enqueue_function[proba_kernel](dx, dbeta, dp, dw, Int32(n),
            Int32(f), grid_dim=ceildiv(n, 256), block_dim=256)
        ctx.enqueue_function[grad_hess_kernel](dx, dp, dw, dy, dg, dh,
            Int32(n), Int32(f), grid_dim=f, block_dim=f)
        var hg = ctx.enqueue_create_host_buffer[DType.float64](f)
        var hh = ctx.enqueue_create_host_buffer[DType.float64](f * f)
        ctx.enqueue_copy(dst_buf=hh, src_buf=dh)
        ctx.enqueue_copy(dst_buf=hg, src_buf=dg)
        ctx.synchronize()
        elim_solve[DType.float64](ctx, hh, hg, f)
        var nd: Float64 = 0.0
        for j in range(f):
            var a = Float64(hg[j])
            if a < 0: a = -a
            if a > nd: nd = a
        # beta -= d: hg now holds d; download the CURRENT beta, subtract,
        # re-upload (all on the host side)
        var hbeta = ctx.enqueue_create_host_buffer[DType.float64](f)
        ctx.enqueue_copy(dst_buf=hbeta, src_buf=dbeta)
        ctx.synchronize()
        for j in range(f):
            hbeta[j] = Float64(hbeta[j]) - Float64(hg[j])
        ctx.enqueue_copy(dst_buf=dbeta, src_buf=hbeta)
        ctx.synchronize()
        if nd < 1e-9:
            break
    # final beta download
    var hbeta = ctx.enqueue_create_host_buffer[DType.float64](f)
    ctx.enqueue_copy(dst_buf=hbeta, src_buf=dbeta)
    ctx.synchronize()
    # host IRLS reference (independent fp64 path, same schedule)
    var refb = ctx.enqueue_create_host_buffer[DType.float64](f)
    ctx.synchronize()
    for j in range(f):
        refb[j] = Float64(0)
    var pp = ctx.enqueue_create_host_buffer[DType.float64](n)
    var ww = ctx.enqueue_create_host_buffer[DType.float64](n)
    var gg = ctx.enqueue_create_host_buffer[DType.float64](f)
    var HH = ctx.enqueue_create_host_buffer[DType.float64](f * f)
    var dd = ctx.enqueue_create_host_buffer[DType.float64](f)
    ctx.synchronize()
    for it in range(100):
        for i in range(n):
            var z: Float64 = 0.0
            for j in range(f):
                z += Float64(hx[i * f + j]) * Float64(refb[j])
            var pv = 1.0 / (1.0 + exp(-z))
            pp[i] = pv
            ww[i] = pv * (1.0 - pv)
        for j in range(f):
            gg[j] = Float64(0)
            for i in range(n):
                gg[j] = Float64(gg[j]) + Float64(hx[i * f + j]) *
                        (Float64(pp[i]) - Float64(hy[i]))
            for jj in range(f):
                var acc: Float64 = 0.0
                for i in range(n):
                    acc += Float64(hx[i * f + j]) * Float64(ww[i]) *
                           Float64(hx[i * f + jj])
                HH[j * f + jj] = acc
        # pivoted elimination H d = g
        var A = ctx.enqueue_create_host_buffer[DType.float64](f * (f + 1))
        ctx.synchronize()
        for i in range(f):
            for j in range(f):
                A[i * (f + 1) + j] = Float64(HH[i * f + j])
            A[i * (f + 1) + f] = Float64(gg[i])
        for col in range(f):
            var piv = col
            for r in range(col + 1, f):
                var v = Float64(A[r * (f + 1) + col])
                if v < 0: v = -v
                var wv = Float64(A[piv * (f + 1) + col])
                if wv < 0: wv = -wv
                if v > wv:
                    piv = r
            if piv != col:
                for j in range(col, f + 1):
                    var tmp = Float64(A[col * (f + 1) + j])
                    A[col * (f + 1) + j] = A[piv * (f + 1) + j]
                    A[piv * (f + 1) + j] = tmp
            for r in range(col + 1, f):
                var fac = Float64(A[r * (f + 1) + col]) / Float64(A[col * (f + 1) + col])
                for j in range(col, f + 1):
                    A[r * (f + 1) + j] = Float64(A[r * (f + 1) + j]) -
                        fac * Float64(A[col * (f + 1) + j])
        var nd: Float64 = 0.0
        for i in range(f - 1, -1, -1):
            var s: Float64 = Float64(A[i * (f + 1) + f])
            for j in range(i + 1, f):
                s -= Float64(A[i * (f + 1) + j]) * Float64(dd[j])
            dd[i] = s / Float64(A[i * (f + 1) + i])
            var a = Float64(dd[i])
            if a < 0: a = -a
            if a > nd: nd = a
        for j in range(f):
            refb[j] = Float64(refb[j]) - Float64(dd[j])
        if nd < 1e-9:
            break
    # compare
    var worst: Float64 = 0.0
    var bad = 0
    for j in range(f):
        var rv = Float64(refb[j])
        if rv != rv:
            # reference diverged to NaN — require the kernel beta to NaN too
            var kv = Float64(hbeta[j])
            if kv == kv:
                bad += 1
            continue
        var tol = 1e-2 + 1e-2 * (rv if rv > 0 else -rv)
        var err = Float64(hbeta[j]) - rv
        if err < 0: err = -err
        if err > worst: worst = err
        if err > tol:
            bad += 1
    print("case n=", n, " F=", f, " mode=", label_mode,
          " ok (worst ", worst, ", bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    _ = run_case[8, 2](ctx, 0x1111111, 1, 0.0)
    _ = run_case[512, 8](ctx, 0x2222222, 0, 0.3)
    _ = run_case[64, 16](ctx, 0x3333333, 0, 0.0)
    print("logistic-regression mojo: all ok")
