# Softmax Attention Backward (LeetGPU #111) — Modular Mojo GPU kernels
# on the GB10. Materialized-intermediate design: P = softmax(QK^T*scale)
# rowwise (thread per row), dP = dO V^T, D_i = rowsum(dP*P), dS =
# (dP − D)*P*scale, then thread-per-element GEMM folds for
# dQ = dS·K, dK = dS^T·Q, dV = P^T·dO. fp64 accumulation. No atomics.
# Self-checks vs an fp64 host reference that first materializes the
# full P and D arrays serially (no per-row recomputation tangle).
# Mojo 1.2.0, max.gpu.
from std.math import ceildiv, exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def p_kernel(q: Pointer[Float32, MutAnyOrigin],
             k: Pointer[Float32, MutAnyOrigin],
             p: Pointer[Float32, MutAnyOrigin],
             M: Int32, N: Int32, d: Int32, scale: Float64):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(M):
        var m: Float64 = -1e30
        var j: Int = 0
        while j < Int(N):
            var acc: Float64 = 0.0
            for e in range(Int(d)):
                acc += Float64(q.unsafe_offset(i * Int(d) + e)[]) * Float64(
                    k.unsafe_offset(j * Int(d) + e)[])
            var sc = acc * scale
            if sc > m:
                m = sc
            j += 1
        var z: Float64 = 0.0
        j = 0
        while j < Int(N):
            var acc: Float64 = 0.0
            for e in range(Int(d)):
                acc += Float64(q.unsafe_offset(i * Int(d) + e)[]) * Float64(
                    k.unsafe_offset(j * Int(d) + e)[])
            var ex = exp(acc * scale - m)
            # store exp into p temporarily (re-normalized below)
            p.unsafe_offset(i * Int(N) + j)[] = Float32(ex)
            z += ex
            j += 1
        j = 0
        while j < Int(N):
            p.unsafe_offset(i * Int(N) + j)[] = Float32(
                Float64(p.unsafe_offset(i * Int(N) + j)[]) / z)
            j += 1


# (p_kernel uses the p buffer itself as the exp scratch — two sweeps,
# no extra allocation)


def dp_kernel(do_: Pointer[Float32, MutAnyOrigin],
              v: Pointer[Float32, MutAnyOrigin],
              dp: Pointer[Float32, MutAnyOrigin],
              M: Int32, N: Int32, d: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var MN = Int(M) * Int(N)
    var i = t // Int(N)
    var j = t % Int(N)
    if t < MN:
        var acc: Float64 = 0.0
        for e in range(Int(d)):
            acc += Float64(do_.unsafe_offset(i * Int(d) + e)[]) * Float64(
                v.unsafe_offset(j * Int(d) + e)[])
        dp.unsafe_offset(i * Int(N) + j)[] = Float32(acc)


def rowsum_kernel(p: Pointer[Float32, MutAnyOrigin],
                  dp: Pointer[Float32, MutAnyOrigin],
                  D: Pointer[Float32, MutAnyOrigin],
                  M: Int32, N: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(M):
        var s: Float64 = 0.0
        for j in range(Int(N)):
            s += Float64(p.unsafe_offset(i * Int(N) + j)[]) * Float64(
                dp.unsafe_offset(i * Int(N) + j)[])
        D.unsafe_offset(i)[] = Float32(s)


def ds_kernel(p: Pointer[Float32, MutAnyOrigin],
              dp: Pointer[Float32, MutAnyOrigin],
              D: Pointer[Float32, MutAnyOrigin],
              ds: Pointer[Float32, MutAnyOrigin],
              M: Int32, N: Int32, scale: Float64):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(M) * Int(N):
        var i = t // Int(N)
        var dd = Float64(D.unsafe_offset(i)[])
        var pv = Float64(p.unsafe_offset(t)[])
        var dv = Float64(dp.unsafe_offset(t)[])
        ds.unsafe_offset(t)[] = Float32((dv - dd) * pv * scale)


def dq_kernel(ds: Pointer[Float32, MutAnyOrigin],
              k: Pointer[Float32, MutAnyOrigin],
              dq: Pointer[Float32, MutAnyOrigin],
              M: Int32, N: Int32, d: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(M) * Int(d):
        var i = t // Int(d)
        var e = t % Int(d)
        var acc: Float64 = 0.0
        for j in range(Int(N)):
            acc += Float64(ds.unsafe_offset(i * Int(N) + j)[]) * Float64(
                k.unsafe_offset(j * Int(d) + e)[])
        dq.unsafe_offset(i * Int(d) + e)[] = Float32(acc)


def dk_kernel(ds: Pointer[Float32, MutAnyOrigin],
              q: Pointer[Float32, MutAnyOrigin],
              dk: Pointer[Float32, MutAnyOrigin],
              M: Int32, N: Int32, d: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(N) * Int(d):
        var j = t // Int(d)
        var e = t % Int(d)
        var acc: Float64 = 0.0
        for i in range(Int(M)):
            acc += Float64(ds.unsafe_offset(i * Int(N) + j)[]) * Float64(
                q.unsafe_offset(i * Int(d) + e)[])
        dk.unsafe_offset(j * Int(d) + e)[] = Float32(acc)


def dv_kernel(p: Pointer[Float32, MutAnyOrigin],
              do_: Pointer[Float32, MutAnyOrigin],
              dv: Pointer[Float32, MutAnyOrigin],
              M: Int32, N: Int32, d: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(N) * Int(d):
        var j = t // Int(d)
        var e = t % Int(d)
        var acc: Float64 = 0.0
        for i in range(Int(M)):
            acc += Float64(p.unsafe_offset(i * Int(N) + j)[]) * Float64(
                do_.unsafe_offset(i * Int(d) + e)[])
        dv.unsafe_offset(j * Int(d) + e)[] = Float32(acc)


def run_case[M: Int, N: Int, d: Int](ctx: DeviceContext, seed: UInt64,
        handmade: Int) raises -> Bool:
    comptime nq = M * d
    comptime nk = N * d
    comptime np_ = M * N
    var hq = ctx.enqueue_create_host_buffer[DType.float32](nq)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](nk)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](nk)
    var hdo = ctx.enqueue_create_host_buffer[DType.float32](nq)
    ctx.synchronize()
    if handmade == 1:
        hq[0] = 1.0
        hq[1] = 0.0
        hq[2] = 0.0
        hq[3] = 0.0
        hq[4] = 0.0
        hq[5] = 1.0
        hq[6] = 0.0
        hq[7] = 0.0
        hk[0] = 1.0
        hk[1] = 0.0
        hk[2] = 0.0
        hk[3] = 0.0
        hk[4] = 0.0
        hk[5] = 1.0
        hk[6] = 0.0
        hk[7] = 0.0
        hk[8] = 0.0
        hk[9] = 0.0
        hk[10] = 1.0
        hk[11] = 0.0
        hv[0] = 1.0
        hv[1] = 2.0
        hv[2] = 3.0
        hv[3] = 4.0
        hv[4] = 5.0
        hv[5] = 6.0
        hv[6] = 7.0
        hv[7] = 8.0
        hv[8] = 9.0
        hv[9] = 10.0
        hv[10] = 11.0
        hv[11] = 12.0
        hdo[0] = 1.0
        hdo[1] = 0.0
        hdo[2] = 0.0
        hdo[3] = 0.0
        hdo[4] = 0.0
        hdo[5] = 1.0
        hdo[6] = 0.0
        hdo[7] = 0.0
    else:
        var rng_state: UInt64 = seed
        for i in range(nq):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hq[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hdo[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(nk):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hk[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hv[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    var scale = 1.0 / sqrt(Float64(d))
    # fp64 host reference: materialize P and D serially
    var href_dq = ctx.enqueue_create_host_buffer[DType.float64](nq)
    var href_dk = ctx.enqueue_create_host_buffer[DType.float64](nk)
    var href_dv = ctx.enqueue_create_host_buffer[DType.float64](nk)
    var href_p = ctx.enqueue_create_host_buffer[DType.float64](np_)
    var href_dp = ctx.enqueue_create_host_buffer[DType.float64](np_)
    var href_D = ctx.enqueue_create_host_buffer[DType.float64](M)
    ctx.synchronize()
    for i in range(M):
        var m: Float64 = -1e30
        for j in range(N):
            var acc: Float64 = 0.0
            for e in range(d):
                acc += Float64(hq[i * d + e]) * Float64(hk[j * d + e])
            var sc = acc * scale
            href_p[i * N + j] = sc
            if sc > m:
                m = sc
        var z: Float64 = 0.0
        for j in range(N):
            href_p[i * N + j] = exp(href_p[i * N + j] - m)
            z += href_p[i * N + j]
        for j in range(N):
            href_p[i * N + j] = href_p[i * N + j] / z
        var Di: Float64 = 0.0
        for j in range(N):
            var dp: Float64 = 0.0
            for e in range(d):
                dp += Float64(hdo[i * d + e]) * Float64(hv[j * d + e])
            href_dp[i * N + j] = dp
            Di += href_p[i * N + j] * dp
        href_D[i] = Di
    # dQ
    for i in range(M):
        for e in range(d):
            var acc: Float64 = 0.0
            for j in range(N):
                var dS = (href_dp[i * N + j] - href_D[i]) * href_p[i * N + j] * scale
                acc += dS * Float64(hk[j * d + e])
            href_dq[i * d + e] = acc
    # dK and dV
    for j in range(N):
        for e in range(d):
            var acck: Float64 = 0.0
            var accv: Float64 = 0.0
            for i in range(M):
                var dS = (href_dp[i * N + j] - href_D[i]) * href_p[i * N + j] * scale
                acck += dS * Float64(hq[i * d + e])
                accv += href_p[i * N + j] * Float64(hdo[i * d + e])
            href_dk[j * d + e] = acck
            href_dv[j * d + e] = accv
    # device path
    var dq = ctx.enqueue_create_buffer[DType.float32](nq)
    var dk = ctx.enqueue_create_buffer[DType.float32](nk)
    var dv = ctx.enqueue_create_buffer[DType.float32](nk)
    var dsb = ctx.enqueue_create_buffer[DType.float32](np_)
    var pb = ctx.enqueue_create_buffer[DType.float32](np_)
    var db_ = ctx.enqueue_create_buffer[DType.float32](M)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.synchronize()
    comptime mt = ceildiv(M, 256)
    comptime nt = ceildiv(N * d, 256)
    ctx.enqueue_function[p_kernel](dq, dk, pb, Int32(M), Int32(N), Int32(d),
        scale, grid_dim=mt, block_dim=256)
    # dp needs dO — dpb currently holds dO; use separate buffers
    var dob = ctx.enqueue_create_buffer[DType.float32](nq)
    var dpb2 = ctx.enqueue_create_buffer[DType.float32](np_)
    ctx.enqueue_copy(dst_buf=dob, src_buf=hdo)
    ctx.synchronize()
    ctx.enqueue_function[dp_kernel](dob, dv, dpb2, Int32(M), Int32(N),
        Int32(d), grid_dim=ceildiv(M * N, 256), block_dim=256)
    ctx.enqueue_function[rowsum_kernel](pb, dpb2, db_, Int32(M), Int32(N),
        grid_dim=mt, block_dim=256)
    ctx.enqueue_function[ds_kernel](pb, dpb2, db_, dsb, Int32(M), Int32(N),
        scale, grid_dim=ceildiv(M * N, 256), block_dim=256)
    var dqo = ctx.enqueue_create_buffer[DType.float32](nq)
    var dko = ctx.enqueue_create_buffer[DType.float32](nk)
    var dvo = ctx.enqueue_create_buffer[DType.float32](nk)
    ctx.enqueue_function[dq_kernel](dsb, dk, dqo, Int32(M), Int32(N),
        Int32(d), grid_dim=ceildiv(M * d, 256), block_dim=256)
    ctx.enqueue_function[dk_kernel](dsb, dq, dko, Int32(M), Int32(N),
        Int32(d), grid_dim=nt, block_dim=256)
    ctx.enqueue_function[dv_kernel](pb, dob, dvo, Int32(M), Int32(N),
        Int32(d), grid_dim=nt, block_dim=256)
    var hdq = ctx.enqueue_create_host_buffer[DType.float32](nq)
    var hdk = ctx.enqueue_create_host_buffer[DType.float32](nk)
    var hdv = ctx.enqueue_create_host_buffer[DType.float32](nk)
    ctx.enqueue_copy(dst_buf=hdq, src_buf=dqo)
    ctx.enqueue_copy(dst_buf=hdk, src_buf=dko)
    ctx.enqueue_copy(dst_buf=hdv, src_buf=dvo)
    ctx.synchronize()
    var bad = 0
    for i in range(nq):
        var got = Float64(hdq[i])
        var want = href_dq[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-4 + 1e-4 * awant:
            bad += 1
            if bad <= 3:
                print("  dq [", i, "] got ", got, " want ", want)
    for i in range(nk):
        var got = Float64(hdk[i])
        var want = href_dk[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-4 + 1e-4 * awant:
            bad += 1
            if bad <= 3:
                print("  dk [", i, "] got ", got, " want ", want)
        got = Float64(hdv[i])
        want = href_dv[i]
        diff = got - want
        if diff < 0:
            diff = -diff
        awant = want if want > 0 else -want
        if diff > 1e-4 + 1e-4 * awant:
            bad += 1
            if bad <= 3:
                print("  dv [", i, "] got ", got, " want ", want)
    print("case M=", M, " N=", N, " d=", d, " handmade=", handmade,
          " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 1, 1](ctx, 0, 2):
        print("FAILED")
        return
    if not run_case[2, 3, 4](ctx, 0, 1):
        print("FAILED")
        return
    if not run_case[16, 16, 8](ctx, 0x1111111, 0):
        print("FAILED")
        return
    if not run_case[30, 15, 7](ctx, 0x2222222, 0):
        print("FAILED")
        return
    if not run_case[100, 255, 50](ctx, 0x3333333, 0):
        print("FAILED")
        return
    print("softmax-attention-backward mojo: all ok")
