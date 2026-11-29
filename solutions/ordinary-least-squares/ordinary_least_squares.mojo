# Ordinary Least Squares (LeetGPU #33) — Modular Mojo GPU kernel on the GB10.
# beta = (X^T X)^{-1} X^T y, X (n,F) full rank, F <= 1000; tol 1e-2+1e-2rel.
# Mojo 1.2.0, max.gpu API. Same split as the CUDA/Triton winners:
#   kernel 1: Gram matrix G = X^T X (upper triangle, fp64 accumulate) and
#     moment b = X^T y — one block per feature i, 256 lanes stride n.
#   kernel 2: mirror upper -> lower triangle.
#   host: Cholesky solve of G beta = b (F <= 1000 -> fp64 Cholesky on the
#     host is 1.7e8 flops worst case, fine; the GPU does the O(n F^2) Gram).
# round-half issues don't apply; everything is fp64.
from std.math import ceildiv, sqrt
from max.gpu.host import DeviceContext, HostBuffer
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def gram_kernel(x: Pointer[Float32, MutAnyOrigin],
                y: Pointer[Float32, MutAnyOrigin],
                g: Pointer[Float64, MutAnyOrigin],
                b: Pointer[Float64, MutAnyOrigin],
                n: Int32, f: Int32):
    # one block per feature i; each thread owns one j >= i (block_dim = F-i
    # capped: launched with block_dim = (F,) and threads j >= i participate)
    var i = Int(block_idx.x)
    var j = Int(thread_idx.x)
    if j >= i and j < Int(f):
        var acc: Float64 = 0.0
        for k in range(Int(n)):
            acc += Float64(x.unsafe_offset(k * Int(f) + i)[]) *
                   Float64(x.unsafe_offset(k * Int(f) + j)[])
        g.unsafe_offset(i * Int(f) + j)[] = acc
    if j == 0:
        var accb: Float64 = 0.0
        for k in range(Int(n)):
            accb += Float64(x.unsafe_offset(k * Int(f) + i)[]) *
                    Float64(y.unsafe_offset(k)[])
        b.unsafe_offset(i)[] = accb


def mirror_kernel(g: Pointer[Float64, MutAnyOrigin], f: Int32):
    var i = Int(block_idx.x)
    var j = Int(thread_idx.x)
    if j < i and j < Int(f):
        var v = g.unsafe_offset(j * Int(f) + i)[]
        g.unsafe_offset(i * Int(f) + j)[] = v


def cholesky_solve_host[bdtype: DType](ctx: DeviceContext, g: HostBuffer,
                        b: HostBuffer, beta: HostBuffer[bdtype], f: Int) raises:
    # Cholesky: G = L L^T (lower), then two triangular solves; scratch host
    # buffers (HostBuffer indexes directly)
    var L = ctx.enqueue_create_host_buffer[DType.float64](f * f)
    ctx.synchronize()
    for i in range(f):
        for j in range(i + 1):
            var s: Float64 = 0.0
            for kk in range(j):
                s += L[i * f + kk] * L[j * f + kk]
            if i == j:
                var d = Float64(g[i * f + i]) - s
                if d <= 0:
                    d = 1e-300
                L[i * f + i] = sqrt(d)
            else:
                L[i * f + j] = (Float64(g[i * f + j]) - s) / Float64(L[j * f + j])
    var z = ctx.enqueue_create_host_buffer[DType.float64](f)
    ctx.synchronize()
    for i in range(f):
        var s: Float64 = Float64(b[i])
        for j in range(i):
            s -= Float64(L[i * f + j]) * Float64(z[j])
        z[i] = Float64(s / Float64(L[i * f + i]))
    for i in range(f - 1, -1, -1):
        var s: Float64 = Float64(z[i])
        for j in range(i + 1, f):
            s -= Float64(L[j * f + i]) * Float64(beta[j])
        beta[i] = Scalar[bdtype](s / Float64(L[i * f + i]))


def run_case[n: Int, f: Int](ctx: DeviceContext, seed: UInt64,
        exact_y: Bool, noise: Float64) raises -> Bool:
    comptime nx = n * f
    var hx = ctx.enqueue_create_host_buffer[DType.float32](nx)
    var hy = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(nx):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # true beta for exact-y cases
    var tb = ctx.enqueue_create_host_buffer[DType.float64](f)
    ctx.synchronize()
    for i in range(f):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        tb[i] = Float64((rng_state >> 33) % 2000) / 1000.0 - 1.0
    for k in range(n):
        var acc: Float64 = 0.0
        for j in range(f):
            acc += Float64(hx[k * f + j]) * tb[j]
        if exact_y:
            hy[k] = Float32(acc)
        else:
            hy[k] = Float32(acc + noise)
    var dx = ctx.enqueue_create_buffer[DType.float32](nx)
    var dy = ctx.enqueue_create_buffer[DType.float32](n)
    var dg = ctx.enqueue_create_buffer[DType.float64](f * f)
    var db = ctx.enqueue_create_buffer[DType.float64](f)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dy, src_buf=hy)
    ctx.enqueue_function[gram_kernel](dx, dy, dg, db, Int32(n), Int32(f),
        grid_dim=f, block_dim=f)
    ctx.enqueue_function[mirror_kernel](dg, Int32(f),
        grid_dim=f, block_dim=f)
    var hg = ctx.enqueue_create_host_buffer[DType.float64](f * f)
    var hb = ctx.enqueue_create_host_buffer[DType.float64](f)
    ctx.enqueue_copy(dst_buf=hg, src_buf=dg)
    ctx.enqueue_copy(dst_buf=hb, src_buf=db)
    ctx.synchronize()
    var hbeta = ctx.enqueue_create_host_buffer[DType.float64](f)
    ctx.synchronize()
    cholesky_solve_host[DType.float64](ctx, hg, hb, hbeta, f)
    # host reference via the same normal equations + Gaussian elimination
    # (independent path): solve directly with Cancellation-free elimination
    var A = ctx.enqueue_create_host_buffer[DType.float64](f * (f + 1))
    ctx.synchronize()
    for i in range(f):
        for j in range(f):
            var s: Float64 = 0.0
            for kk in range(n):
                s += Float64(hx[kk * f + i]) * Float64(hx[kk * f + j])
            A[i * (f + 1) + j] = s
        var s: Float64 = 0.0
        for kk in range(n):
            s += Float64(hx[kk * f + i]) * Float64(hy[kk])
        A[i * (f + 1) + f] = s
    for col in range(f):
        var piv = col
        for r in range(col + 1, f):
            var v = A[r * (f + 1) + col]
            if v < 0: v = -v
            var w = A[piv * (f + 1) + col]
            if w < 0: w = -w
            if v > w:
                piv = r
        if piv != col:
            for j in range(col, f + 1):
                var tmp = A[col * (f + 1) + j]
                A[col * (f + 1) + j] = A[piv * (f + 1) + j]
                A[piv * (f + 1) + j] = tmp
        for r in range(col + 1, f):
            var fac = A[r * (f + 1) + col] / A[col * (f + 1) + col]
            for j in range(col, f + 1):
                A[r * (f + 1) + j] -= fac * A[col * (f + 1) + j]
    var refb = ctx.enqueue_create_host_buffer[DType.float64](f)
    ctx.synchronize()
    for i in range(f - 1, -1, -1):
        var s: Float64 = A[i * (f + 1) + f]
        for j in range(i + 1, f):
            s -= Float64(A[i * (f + 1) + j]) * Float64(refb[j])
        refb[i] = s / Float64(A[i * (f + 1) + i])
    var worst: Float64 = 0.0
    for i in range(f):
        var rv = Float64(refb[i])
        if rv < 0.0:
            rv = -rv
        var tol = 1e-2 + 1e-2 * rv
        var err = Float64(hbeta[i]) - Float64(refb[i])
        if err < 0: err = -err
        if err > tol:
            print("  beta[", i, "] got ", Float64(hbeta[i]), " want ", Float64(refb[i]))
            worst = 1e30
    if worst == 0.0:
        print("case n=", n, " F=", f, " ok")
        return True
    print("case n=", n, " F=", f, " FAILED")
    return False


def main() raises:
    var ctx = DeviceContext()
    if not run_case[5, 3](ctx, 0x1111111, False, 0.0):
        print("FAILED")
        return
    if not run_case[256, 8](ctx, 0x2222222, False, 0.01):
        print("FAILED")
        return
    if not run_case[4096, 128](ctx, 0x3333333, True, 0.0):
        print("FAILED")
        return
    if not run_case[32, 32](ctx, 0x4444444, False, 0.0):
        print("FAILED")
        return
    print("ordinary-least-squares mojo: all ok")
