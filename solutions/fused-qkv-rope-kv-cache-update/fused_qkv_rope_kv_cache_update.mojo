# Fused QKV Projection with RoPE and KV Cache Update (LeetGPU #115,
# medium) — Modular Mojo GPU kernels on the GB10. Decode step:
#   qkv = x @ W_qkv (thread per (b, n), fp64 fold over d_model)
#   RoPE rotate-half on q (-> Q_out) and k (-> K_cache[b,h,pos]);
#   v scattered unrotated into V_cache[b,h,pos]; other slots untouched.
# One thread per (b, head, lane): head programs handle q head h and,
# for h < HKV, also KV head h (GQA, Hq multiple of Hkv). Lane j uses
# c/s at j % half and partner lane (j + half) % D (both halves of the
# rotate-half transform — the Triton lesson applied up front).
# fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def qkv_kernel(x: Pointer[Float32, MutAnyOrigin],
               w: Pointer[Float32, MutAnyOrigin],
               o: Pointer[Float32, MutAnyOrigin],
               DM: Int32, N: Int32, B: Int32):
    # thread per (b, n): o[b, n] = Σ_k x[b,k] * W[k,n]
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(B) * Int(N):
        var idx = t
        var n = idx % Int(N)
        var b = idx // Int(N)
        var acc: Float32 = 0.0
        var k: Int = 0
        while k < Int(DM):
            acc += Float32(x.unsafe_offset(b * Int(DM) + k)[]) * \
                Float32(w.unsafe_offset(k * Int(N) + n)[])
            k += 1
        o.unsafe_offset(idx)[] = Float32(acc)


def rope_scatter_kernel(qkv: Pointer[Float32, MutAnyOrigin],
                        cs: Pointer[Float32, MutAnyOrigin],
                        pos: Pointer[Int32, MutAnyOrigin],
                        qo: Pointer[Float32, MutAnyOrigin],
                        kc: Pointer[Float32, MutAnyOrigin],
                        vc: Pointer[Float32, MutAnyOrigin],
                        HQ: Int32, HKV: Int32, D: Int32, N: Int32,
                        SM: Int32, B: Int32):
    # thread per (b, head, lane): flat t -> b, hq, lane
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var lanes = Int(D)
    var heads = Int(HQ)
    if t < Int(B) * heads * lanes:
        var lane = t % lanes
        var hq = (t // lanes) % heads
        var b = t // (lanes * heads)
        var half = lanes // 2
        var p = Int(pos.unsafe_offset(b)[])
        var lc = lane % half
        var lp = (lane + half) % lanes
        var c = Float32(cs.unsafe_offset(p * lanes + lc)[])
        var sv = Float32(cs.unsafe_offset(p * lanes + half + lc)[])
        var sgn: Float32 = -1.0 if lane < half else 1.0
        # q head
        var base = b * Int(N) + hq * lanes
        var tv = Float32(qkv.unsafe_offset(base + lane)[])
        var tp = Float32(qkv.unsafe_offset(base + lp)[])
        qo.unsafe_offset((b * heads + hq) * lanes + lane)[] = \
            Float32(tv * c + sgn * tp * sv)
        # KV head hq (GQA: first HKV heads only)
        if hq < Int(HKV):
            var kbase = b * Int(N) + Int(HQ) * lanes + hq * lanes
            var kt = Float32(qkv.unsafe_offset(kbase + lane)[])
            var ktp = Float32(qkv.unsafe_offset(kbase + lp)[])
            var krow = ((b * Int(HKV) + hq) * Int(SM) + p) * lanes
            kc.unsafe_offset(krow + lane)[] = Float32(kt * c + sgn * ktp * sv)
            var vt = Float32(qkv.unsafe_offset(kbase + Int(HKV) * lanes + lane)[])
            vc.unsafe_offset(krow + lane)[] = Float32(vt)


def run_case[B: Int, DM: Int, HQ: Int, HKV: Int, D: Int, S: Int](
        ctx: DeviceContext, seed: UInt64, kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random
    comptime b_n = B
    comptime dm = DM
    comptime hq_n = HQ
    comptime hkv = HKV
    comptime d = D
    comptime smax = S
    comptime n = (hq_n + 2 * hkv) * d
    var hx = ctx.enqueue_create_host_buffer[DType.float32](b_n * dm)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](dm * n)
    var hcs = ctx.enqueue_create_host_buffer[DType.float32](smax * d)
    var hpos = ctx.enqueue_create_host_buffer[DType.int32](b_n)
    var hkc = ctx.enqueue_create_host_buffer[DType.float32](b_n * hkv * smax * d)
    var hvc = ctx.enqueue_create_host_buffer[DType.float32](b_n * hkv * smax * d)
    var hqo = ctx.enqueue_create_host_buffer[DType.float32](b_n * hq_n * d)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        hx[0] = 1.0
        hx[1] = 0.0
        hw[0] = 1.0
        hw[1] = 0.0
        hw[2] = 0.0
        hw[3] = 1.0
        hw[4] = 1.0
        hw[5] = 1.0
        hw[6] = 0.0
        hw[7] = 1.0
        hw[8] = 1.0
        hw[9] = 0.0
        hw[10] = 2.0
        hw[11] = 2.0
        hcs[0] = 1.0
        hcs[1] = 0.0
        hcs[2] = 0.5403023
        hcs[3] = 0.8414710
        hpos[0] = 1
        for i in range(b_n * hkv * smax * d):
            hkc[i] = 0.0
            hvc[i] = 0.0
    else:
        for i in range(b_n * dm):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(dm * n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hw[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(smax * d):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hcs[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(b_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hpos[i] = Int32((rng_state >> 33) % UInt64(smax))
        for i in range(b_n * hkv * smax * d):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hkc[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hvc[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference
    var rqkv = ctx.enqueue_create_host_buffer[DType.float64](b_n * n)
    var rqo = ctx.enqueue_create_host_buffer[DType.float64](b_n * hq_n * d)
    var rkc = ctx.enqueue_create_host_buffer[DType.float64](b_n * hkv * smax * d)
    var rvc = ctx.enqueue_create_host_buffer[DType.float64](b_n * hkv * smax * d)
    ctx.synchronize()
    for i in range(b_n * n):
        rqkv[i] = 0.0
        var k: Int = 0
        while k < dm:
            rqkv[i] += Float64(hx[(i // n) * dm + k]) * Float64(hw[(k * n) + (i % n)])
            k += 1
    for i in range(b_n * hkv * smax * d):
        rkc[i] = Float64(hkc[i])
        rvc[i] = Float64(hvc[i])
    for bb in range(b_n):
        var p = Int(hpos[bb])
        var half = d // 2
        # q heads
        for h in range(hq_n):
            for lane in range(d):
                var lc = lane % half
                var lp = (lane + half) % d
                var c = Float64(hcs[p * d + lc])
                var sv = Float64(hcs[p * d + half + lc])
                var sgn: Float64 = -1.0 if lane < half else 1.0
                var base = bb * n + h * d
                var tv = rqkv[base + lane]
                var tp = rqkv[base + lp]
                rqo[(bb * hq_n + h) * d + lane] = tv * c + sgn * tp * sv
        # k/v heads
        for h in range(hkv):
            for lane in range(d):
                var lc = lane % half
                var lp = (lane + half) % d
                var c = Float64(hcs[p * d + lc])
                var sv = Float64(hcs[p * d + half + lc])
                var sgn: Float64 = -1.0 if lane < half else 1.0
                var kbase = bb * n + hq_n * d + h * d
                var kt = rqkv[kbase + lane]
                var ktp = rqkv[kbase + lp]
                var krow = ((bb * hkv + h) * smax + p) * d
                rkc[krow + lane] = kt * c + sgn * ktp * sv
                rvc[krow + lane] = rqkv[kbase + hkv * d + lane]
    # device path
    var dx = ctx.enqueue_create_buffer[DType.float32](b_n * dm)
    var dw = ctx.enqueue_create_buffer[DType.float32](dm * n)
    var dcs = ctx.enqueue_create_buffer[DType.float32](smax * d)
    var dpos = ctx.enqueue_create_buffer[DType.int32](b_n)
    var dkc = ctx.enqueue_create_buffer[DType.float32](b_n * hkv * smax * d)
    var dvc = ctx.enqueue_create_buffer[DType.float32](b_n * hkv * smax * d)
    var dqo = ctx.enqueue_create_buffer[DType.float32](b_n * hq_n * d)
    var dqkv = ctx.enqueue_create_buffer[DType.float32](b_n * n)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.enqueue_copy(dst_buf=dcs, src_buf=hcs)
    ctx.enqueue_copy(dst_buf=dpos, src_buf=hpos)
    ctx.enqueue_copy(dst_buf=dkc, src_buf=hkc)
    ctx.enqueue_copy(dst_buf=dvc, src_buf=hvc)
    ctx.synchronize()
    var total = b_n * n
    ctx.enqueue_function[qkv_kernel](dx, dw, dqkv, Int32(dm), Int32(n),
        Int32(b_n), grid_dim=(total + 255) // 256, block_dim=256)
    var total2 = b_n * hq_n * d
    ctx.enqueue_function[rope_scatter_kernel](dqkv, dcs, dpos, dqo, dkc,
        dvc, Int32(hq_n), Int32(hkv), Int32(d), Int32(n), Int32(smax),
        Int32(b_n), grid_dim=(total2 + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=hqo, src_buf=dqo)
    ctx.enqueue_copy(dst_buf=hkc, src_buf=dkc)
    ctx.enqueue_copy(dst_buf=hvc, src_buf=dvc)
    ctx.synchronize()
    var bad = 0
    for i in range(b_n * hq_n * d):
        var got = Float64(hqo[i])
        var want = rqo[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  q[", i, "] got ", got, " want ", want)
    for i in range(b_n * hkv * smax * d):
        var got = Float64(hkc[i])
        var want = rkc[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  kc[", i, "] got ", got, " want ", want)
        got = Float64(hvc[i])
        want = rvc[i]
        diff = got - want
        if diff < 0:
            diff = -diff
        awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  vc[", i, "] got ", got, " want ", want)
    print("case B=", b_n, " dm=", dm, " Hq=", hq_n, " Hkv=", hkv,
        " D=", d, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 2, 1, 1, 2, 2](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[1, 8, 4, 2, 4, 16](ctx, 0x1111111, 1):
        print("FAILED")
        return
    if not run_case[4, 16, 4, 4, 2, 32](ctx, 0x2222222, 1):
        print("FAILED")
        return
    if not run_case[8, 64, 8, 2, 16, 64](ctx, 0x3333333, 1):
        print("FAILED")
        return
    if not run_case[16, 128, 8, 2, 32, 64](ctx, 0x4444444, 1):
        print("FAILED")
        return
    print("fused-qkv-rope-kv-cache-update mojo: all ok")
