# TurboQuant KV attention (LeetGPU #95, hard) — Modular Mojo GPU
# kernels on the GB10. The CUDA-harness cell formula, factorized:
# key-side vectors stay UNROTATED —
#   scores[b,s] = sum_d codebook[K_idx[s,d]]·QP[b,d]
#               + (√(π/2)/D)·γ_s·sum_d signs[s,d]·QS[b,d]
# with QP = Q·Pi, QS = Q·S_mat ((B, D), row-per-program fp64 fold),
# then one thread per (b, s) cell folding D in fp64 (codebook gather
# via the UInt8 index). fp64 accumulation; fp32 I/O.
# Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def qproj_kernel(q: Pointer[Float32, MutAnyOrigin],
                 m: Pointer[Float32, MutAnyOrigin],
                 o: Pointer[Float32, MutAnyOrigin],
                 B: Int32, D: Int32):
    # o[b, d] = sum_k Q[b,k] * Mat[k,d]; one thread per (b, d)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(B) * Int(D):
        var b = t // Int(D)
        var dd = t % Int(D)
        var acc: Float64 = 0.0
        var k: Int = 0
        while k < Int(D):
            acc += Float64(q.unsafe_offset(b * Int(D) + k)[]) * Float64(
                m.unsafe_offset(k * Int(D) + dd)[])
            k += 1
        o.unsafe_offset(t)[] = Float32(acc)


def score_kernel(qp: Pointer[Float32, MutAnyOrigin],
                 qs: Pointer[Float32, MutAnyOrigin],
                 ki: Pointer[UInt8, MutAnyOrigin],
                 sg: Pointer[Int8, MutAnyOrigin],
                 gm: Pointer[Float32, MutAnyOrigin],
                 cb: Pointer[Float32, MutAnyOrigin],
                 o: Pointer[Float32, MutAnyOrigin],
                 S: Int32, D: Int32, scale: Float32, B: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(B) * Int(S):
        var b = t // Int(S)
        var s = t % Int(S)
        var acc: Float64 = 0.0
        var d: Int = 0
        while d < Int(D):
            var idx = Int(ki.unsafe_offset(s * Int(D) + d)[])
            var cbv = Float64(cb.unsafe_offset(idx)[])
            var sgx = Float64(sg.unsafe_offset(s * Int(D) + d)[])
            acc += cbv * Float64(qp.unsafe_offset(b * Int(D) + d)[]) + \
                Float64(scale) * Float64(gm.unsafe_offset(s)[]) * sgx * \
                Float64(qs.unsafe_offset(b * Int(D) + d)[])
            d += 1
        o.unsafe_offset(t)[] = Float32(acc)


def run_case[B: Int, S: Int, D: Int, C: Int](ctx: DeviceContext,
        seed: UInt64, gamma_zero: Int) raises -> Bool:
    comptime b = B
    comptime s = S
    comptime d = D
    comptime c = C
    var hq = ctx.enqueue_create_host_buffer[DType.float32](b * d)
    var hki = ctx.enqueue_create_host_buffer[DType.uint8](s * d)
    var hsg = ctx.enqueue_create_host_buffer[DType.int8](s * d)
    var hgm = ctx.enqueue_create_host_buffer[DType.float32](s)
    var hpi = ctx.enqueue_create_host_buffer[DType.float32](d * d)
    var hsm = ctx.enqueue_create_host_buffer[DType.float32](d * d)
    var hcb = ctx.enqueue_create_host_buffer[DType.float32](c)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](b * s)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    # codebook: evenly spaced [-1, 1]
    for i in range(c):
        hcb[i] = Float32(-1.0 + 2.0 * Float64(i) / Float64(c - 1))
    # Q, K random; encode K the TurboQuant way (host)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](s * d)
    ctx.synchronize()
    for i in range(b * d):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hq[i] = 0.5 * (Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0)
    for i in range(s * d):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hk[i] = 0.3 * (Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0)
    # Pi: identity-ish orthogonal (identity for simplicity — the
    # encoder itself is not graded; any orthogonal Pi exercises the
    # same kernel math)
    for i in range(d):
        for j in range(d):
            hpi[i * d + j] = 1.0 if i == j else 0.0
    # S_mat random gaussian-ish
    for i in range(d * d):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hsm[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # encode: y = K @ Pi (identity -> y = K); nearest centroid;
    # residual r = K - cb[best]; gamma = ||r||; signs = sign(r @ S_mat^T)
    for i in range(s):
        var nrm: Float64 = 0.0
        for j in range(d):
            var y = Float64(hk[i * d + j])
            var best: Int = 0
            var bd: Float64 = 1e30
            for kk in range(c):
                var df = y - Float64(hcb[kk])
                if df < 0:
                    df = -df
                if df < bd:
                    bd = df
                    best = kk
            hki[i * d + j] = UInt8(best)
            var r = y - Float64(hcb[best])
            # store r temporarily in a scratch... accumulate squared norm
            nrm += r * r
            # signs need r again — recompute below in a second pass
        hgm[i] = Float32(0.0 if gamma_zero == 1 else nrm ** 0.5)
    for i in range(s):
        for j in range(d):
            if gamma_zero == 1:
                hsg[i * d + j] = 1
            else:
                # recompute r for the sign
                var y = Float64(hk[i * d + j])
                var best = Int(hki[i * d + j])
                var r = y - Float64(hcb[best])
                # proj = r @ S_mat^T row j: sum_k r[k]*S_mat[j, k] — needs
                # the full r row; do the full-row projection here
                var acc: Float64 = 0.0
                for k2 in range(d):
                    var y2 = Float64(hk[i * d + k2])
                    var b2 = Int(hki[i * d + k2])
                    var r2 = y2 - Float64(hcb[b2])
                    acc += r2 * Float64(hsm[j * d + k2])
                hsg[i * d + j] = 1 if acc > 0 else -1
    # fp64 host reference (harness formula)
    var href = ctx.enqueue_create_host_buffer[DType.float64](b * s)
    ctx.synchronize()
    var scale = (3.141592653589793 / 2.0) ** 0.5 / Float64(d)
    for bb in range(b):
        for ss in range(s):
            var acc: Float64 = 0.0
            for dd in range(d):
                var qpd: Float64 = 0.0
                var qsd: Float64 = 0.0
                for k in range(d):
                    qpd += Float64(hq[bb * d + k]) * Float64(hpi[k * d + dd])
                    qsd += Float64(hq[bb * d + k]) * Float64(hsm[k * d + dd])
                acc += Float64(hcb[Int(hki[ss * d + dd])]) * qpd + \
                    scale * Float64(hgm[ss]) * Float64(hsg[ss * d + dd]) * qsd
            href[bb * s + ss] = acc
    # device path
    var dq = ctx.enqueue_create_buffer[DType.float32](b * d)
    var dqp = ctx.enqueue_create_buffer[DType.float32](b * d)
    var dqs = ctx.enqueue_create_buffer[DType.float32](b * d)
    var dki = ctx.enqueue_create_buffer[DType.uint8](s * d)
    var dsg = ctx.enqueue_create_buffer[DType.int8](s * d)
    var dgm = ctx.enqueue_create_buffer[DType.float32](s)
    var dpi = ctx.enqueue_create_buffer[DType.float32](d * d)
    var dsm = ctx.enqueue_create_buffer[DType.float32](d * d)
    var dcb = ctx.enqueue_create_buffer[DType.float32](c)
    var do_ = ctx.enqueue_create_buffer[DType.float32](b * s)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dki, src_buf=hki)
    ctx.enqueue_copy(dst_buf=dsg, src_buf=hsg)
    ctx.enqueue_copy(dst_buf=dgm, src_buf=hgm)
    ctx.enqueue_copy(dst_buf=dpi, src_buf=hpi)
    ctx.enqueue_copy(dst_buf=dsm, src_buf=hsm)
    ctx.enqueue_copy(dst_buf=dcb, src_buf=hcb)
    ctx.synchronize()
    ctx.enqueue_function[qproj_kernel](dq, dpi, dqp, Int32(b), Int32(d),
        grid_dim=(b * d + 255) // 256, block_dim=256)
    ctx.enqueue_function[qproj_kernel](dq, dsm, dqs, Int32(b), Int32(d),
        grid_dim=(b * d + 255) // 256, block_dim=256)
    var scale32 = Float32(scale)
    ctx.enqueue_function[score_kernel](dqp, dqs, dki, dsg, dgm, dcb, do_,
        Int32(s), Int32(d), scale32, Int32(b),
        grid_dim=(b * s + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(b * s):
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
    print("case B=", b, " S=", s, " D=", d, " C=", c, " gz=",
        gamma_zero, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 3, 2, 4](ctx, 0, 1):
        print("FAILED")
        return
    if not run_case[1, 1, 1, 2](ctx, 0x1111111, 0):
        print("FAILED")
        return
    if not run_case[2, 3, 4, 4](ctx, 0x2222222, 1):
        print("FAILED")
        return
    if not run_case[8, 64, 64, 16](ctx, 0x3333333, 0):
        print("FAILED")
        return
    if not run_case[3, 30, 50, 256](ctx, 0x4444444, 0):
        print("FAILED")
        return
    if not run_case[16, 256, 128, 16](ctx, 0x5555555, 0):
        print("FAILED")
        return
    print("turboquant-attention mojo: all ok")
