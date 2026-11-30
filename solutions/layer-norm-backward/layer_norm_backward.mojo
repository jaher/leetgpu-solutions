# Layer Norm Backward (LeetGPU #144, medium) — Modular Mojo GPU
# kernels on the GB10. mean/rstd SAVED (not recomputed), fp64:
#   dx_kernel: one thread per row — 2 passes over C: mg = mean(g),
#     mgx = mean(g·xhat); then dx = r(g − mg − xhat·mgx).
#   dgamma_kernel: thread per column — strided rows, xhat from the
#     saved stats; dgamma_j = Σ_i dy_ij·xhat_ij.
#   dbeta_kernel: thread per column — dbeta_j = Σ_i dy_ij.
# fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def dx_kernel(x: Pointer[Float32, MutAnyOrigin],
              dy: Pointer[Float32, MutAnyOrigin],
              g: Pointer[Float32, MutAnyOrigin],
              m: Pointer[Float32, MutAnyOrigin],
              r: Pointer[Float32, MutAnyOrigin],
              dx: Pointer[Float32, MutAnyOrigin],
              C: Int32):
    var i = Int(block_idx.x)
    var mu = Float32(m.unsafe_offset(i)[])
    var rr = Float32(r.unsafe_offset(i)[])
    var inv_c = 1.0 / Float32(C)
    var mg: Float32 = 0.0
    var mgx: Float32 = 0.0
    var j: Int = 0
    while j < Int(C):
        var gv = Float32(dy.unsafe_offset(i * Int(C) + j)[]) * \
            Float32(g.unsafe_offset(j)[])
        var xhat = (Float32(x.unsafe_offset(i * Int(C) + j)[]) - mu) * rr
        mg += gv
        mgx += gv * xhat
        j += 1
    mg *= inv_c
    mgx *= inv_c
    j = 0
    while j < Int(C):
        var gv = Float32(dy.unsafe_offset(i * Int(C) + j)[]) * \
            Float32(g.unsafe_offset(j)[])
        var xhat = (Float32(x.unsafe_offset(i * Int(C) + j)[]) - mu) * rr
        dx.unsafe_offset(i * Int(C) + j)[] = Float32(
            rr * (gv - mg - xhat * mgx))
        j += 1


def dgamma_kernel(x: Pointer[Float32, MutAnyOrigin],
                  dy: Pointer[Float32, MutAnyOrigin],
                  g: Pointer[Float32, MutAnyOrigin],
                  m: Pointer[Float32, MutAnyOrigin],
                  r: Pointer[Float32, MutAnyOrigin],
                  dg: Pointer[Float32, MutAnyOrigin],
                  N: Int32, C: Int32):
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j < Int(C):
        var acc: Float32 = 0.0
        var i: Int = 0
        while i < Int(N):
            var mu = Float32(m.unsafe_offset(i)[])
            var rr = Float32(r.unsafe_offset(i)[])
            var xhat = (Float32(x.unsafe_offset(i * Int(C) + j)[]) - mu) * rr
            acc += Float32(dy.unsafe_offset(i * Int(C) + j)[]) * xhat
            i += 1
        dg.unsafe_offset(j)[] = Float32(acc)


def dbeta_kernel(dy: Pointer[Float32, MutAnyOrigin],
                 db: Pointer[Float32, MutAnyOrigin],
                 N: Int32, C: Int32):
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j < Int(C):
        var acc: Float32 = 0.0
        var i: Int = 0
        while i < Int(N):
            acc += Float32(dy.unsafe_offset(i * Int(C) + j)[])
            i += 1
        db.unsafe_offset(j)[] = Float32(acc)


def run_case[N: Int, C: Int](ctx: DeviceContext, kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random (consistent mean/rstd);
    # 2: zero dy; 3: extremes
    comptime n = N
    comptime c_n = C
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n * c_n)
    var hdy = ctx.enqueue_create_host_buffer[DType.float32](n * c_n)
    var hg = ctx.enqueue_create_host_buffer[DType.float32](c_n)
    var hm = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hr = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hdx = ctx.enqueue_create_host_buffer[DType.float32](n * c_n)
    var hdg = ctx.enqueue_create_host_buffer[DType.float32](c_n)
    var hdb = ctx.enqueue_create_host_buffer[DType.float32](c_n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x144144144
    if kind == 0:
        hx[0] = 1.0
        hx[1] = 2.0
        hx[2] = 3.0
        hx[3] = 4.0
        hx[4] = -1.0
        hx[5] = 0.0
        hx[6] = 0.0
        hx[7] = 1.0
        hdy[0] = 1.0
        hdy[1] = 1.0
        hdy[2] = 1.0
        hdy[3] = 1.0
        hdy[4] = 1.0
        hdy[5] = 0.0
        hdy[6] = 0.0
        hdy[7] = 1.0
        for j in range(c_n):
            hg[j] = 1.0
        hm[0] = 2.5
        hm[1] = 0.0
        hr[0] = 0.8944271909999159
        hr[1] = 1.4142135623730951
    elif kind == 2:
        for i in range(n * c_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            hdy[i] = 0.0
        for j in range(c_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hg[j] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
        for i in range(n):
            var mu: Float64 = 0.0
            for j in range(c_n):
                mu += Float64(hx[i * c_n + j])
            mu /= Float64(c_n)
            var v2: Float64 = 0.0
            for j in range(c_n):
                var df = Float64(hx[i * c_n + j]) - mu
                v2 += df * df
            v2 /= Float64(c_n)
            hm[i] = Float32(mu)
            hr[i] = Float32(1.0 / (v2 + 1e-5) ** 0.5)
    elif kind == 3:
        for i in range(n):
            for j in range(c_n):
                hx[i * c_n + j] = 250.0 if (i + j) % 2 == 0 else -250.0
                rng_state = rng_state * 6364136223846793005 + 1442695040888963407
                hdy[i * c_n + j] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            var mu: Float64 = 0.0
            for j in range(c_n):
                mu += Float64(hx[i * c_n + j])
            mu /= Float64(c_n)
            var v2: Float64 = 0.0
            for j in range(c_n):
                var df = Float64(hx[i * c_n + j]) - mu
                v2 += df * df
            v2 /= Float64(c_n)
            hm[i] = Float32(mu)
            hr[i] = Float32(1.0 / (v2 + 1e-5) ** 0.5)
        for j in range(c_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hg[j] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
    else:
        for i in range(n):
            for j in range(c_n):
                rng_state = rng_state * 6364136223846793005 + 1442695040888963407
                hx[i * c_n + j] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
                rng_state = rng_state * 6364136223846793005 + 1442695040888963407
                hdy[i * c_n + j] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            var mu: Float64 = 0.0
            for j in range(c_n):
                mu += Float64(hx[i * c_n + j])
            mu /= Float64(c_n)
            var v2: Float64 = 0.0
            for j in range(c_n):
                var df = Float64(hx[i * c_n + j]) - mu
                v2 += df * df
            v2 /= Float64(c_n)
            hm[i] = Float32(mu)
            hr[i] = Float32(1.0 / (v2 + 1e-5) ** 0.5)
        for j in range(c_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hg[j] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
    # fp64 host reference
    var rdx = ctx.enqueue_create_host_buffer[DType.float64](n * c_n)
    var rdg = ctx.enqueue_create_host_buffer[DType.float64](c_n)
    var rdb = ctx.enqueue_create_host_buffer[DType.float64](c_n)
    var rxh = ctx.enqueue_create_host_buffer[DType.float64](n * c_n)
    var rmg = ctx.enqueue_create_host_buffer[DType.float64](n)
    var rmgx = ctx.enqueue_create_host_buffer[DType.float64](n)
    ctx.synchronize()
    var inv_c = 1.0 / Float64(c_n)
    for i in range(n):
        var mu = Float64(hm[i])
        var rr = Float64(hr[i])
        for j in range(c_n):
            rxh[i * c_n + j] = (Float64(hx[i * c_n + j]) - mu) * rr
    for i in range(n):
        var sg: Float64 = 0.0
        var sgx: Float64 = 0.0
        for j in range(c_n):
            var gv = Float64(hdy[i * c_n + j]) * Float64(hg[j])
            sg += gv
            sgx += gv * rxh[i * c_n + j]
        rmg[i] = sg * inv_c
        rmgx[i] = sgx * inv_c
    for i in range(n):
        for j in range(c_n):
            var gv = Float64(hdy[i * c_n + j]) * Float64(hg[j])
            rdx[i * c_n + j] = Float64(hr[i]) * (gv - rmg[i] -
                rxh[i * c_n + j] * rmgx[i])
    for j in range(c_n):
        var ag: Float64 = 0.0
        var ab: Float64 = 0.0
        for i in range(n):
            ag += Float64(hdy[i * c_n + j]) * rxh[i * c_n + j]
            ab += Float64(hdy[i * c_n + j])
        rdg[j] = ag
        rdb[j] = ab
    # device path
    var dx_ = ctx.enqueue_create_buffer[DType.float32](n * c_n)
    var ddy = ctx.enqueue_create_buffer[DType.float32](n * c_n)
    var dg_ = ctx.enqueue_create_buffer[DType.float32](c_n)
    var dm = ctx.enqueue_create_buffer[DType.float32](n)
    var dr = ctx.enqueue_create_buffer[DType.float32](n)
    var ddx = ctx.enqueue_create_buffer[DType.float32](n * c_n)
    var ddg = ctx.enqueue_create_buffer[DType.float32](c_n)
    var ddb = ctx.enqueue_create_buffer[DType.float32](c_n)
    ctx.enqueue_copy(dst_buf=dx_, src_buf=hx)
    ctx.enqueue_copy(dst_buf=ddy, src_buf=hdy)
    ctx.enqueue_copy(dst_buf=dg_, src_buf=hg)
    ctx.enqueue_copy(dst_buf=dm, src_buf=hm)
    ctx.enqueue_copy(dst_buf=dr, src_buf=hr)
    ctx.synchronize()
    ctx.enqueue_function[dx_kernel](dx_, ddy, dg_, dm, dr, ddx,
        Int32(c_n), grid_dim=n, block_dim=1)
    ctx.enqueue_function[dgamma_kernel](dx_, ddy, dg_, dm, dr, ddg,
        Int32(n), Int32(c_n), grid_dim=(c_n + 255) // 256, block_dim=256)
    ctx.enqueue_function[dbeta_kernel](ddy, ddb, Int32(n), Int32(c_n),
        grid_dim=(c_n + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=hdx, src_buf=ddx)
    ctx.enqueue_copy(dst_buf=hdg, src_buf=ddg)
    ctx.enqueue_copy(dst_buf=hdb, src_buf=ddb)
    ctx.synchronize()
    var bad = 0
    for i in range(n * c_n):
        var got = Float64(hdx[i])
        var want = rdx[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  dx[", i, "] got ", got, " want ", want)
    for j in range(c_n):
        var got = Float64(hdg[j])
        var want = rdg[j]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  dg[", j, "] got ", got, " want ", want)
        got = Float64(hdb[j])
        want = rdb[j]
        diff = got - want
        if diff < 0:
            diff = -diff
        awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  db[", j, "] got ", got, " want ", want)
    print("case N=", n, " C=", c_n, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 4](ctx, 0):
        print("FAILED")
        return
    if not run_case[1, 16](ctx, 1):
        print("FAILED")
        return
    if not run_case[8, 1](ctx, 1):
        print("FAILED")
        return
    if not run_case[4, 8](ctx, 1):
        print("FAILED")
        return
    if not run_case[4, 8](ctx, 2):
        print("FAILED")
        return
    if not run_case[4, 8](ctx, 3):
        print("FAILED")
        return
    print("layer-norm-backward mojo: all ok")
