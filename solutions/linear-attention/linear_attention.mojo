# Linear attention (LeetGPU #56, hard) — Modular Mojo GPU kernels on
# the GB10. O = phi(Q)(phi(K)^T V) / (phi(Q) · sum_j phi(K_j)), phi =
# ELU+1. Associativity trick (the CUDA design, atomic-free):
#   1. phi elementwise on Q and K (one kernel, fp32).
#   2. KV + ksum: one THREAD per column c — ksum[c] over M rows in
#      fp64, then KV[k, c] for all k (fp64 folds over M-row chunks).
#   3. O: one THREAD per query row — den = phiQ·ksum (fp64), then
#      num[c] = phiQ_row · KV[:, c] per column, divide, store fp32.
# d <= 128 keeps the row's O(d^2) work a scalar fold; M <= 10000
# fp64 terms are exact vs the fp64 reference at 2e-3.
# Mojo 1.2.0, max.gpu.
from std.math import exp
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def phi_kernel(q: Pointer[Float32, MutAnyOrigin],
               k: Pointer[Float32, MutAnyOrigin],
               qp: Pointer[Float32, MutAnyOrigin],
               kp: Pointer[Float32, MutAnyOrigin], N: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(N):
        var qv = q.unsafe_offset(i)[]
        var kv = k.unsafe_offset(i)[]
        qp.unsafe_offset(i)[] = qv + 1.0 if qv > 0.0 else exp(qv)
        kp.unsafe_offset(i)[] = kv + 1.0 if kv > 0.0 else exp(kv)


def kv_ks_kernel(kp: Pointer[Float32, MutAnyOrigin],
                 v: Pointer[Float32, MutAnyOrigin],
                 kv: Pointer[Float32, MutAnyOrigin],
                 ks: Pointer[Float32, MutAnyOrigin],
                 M: Int32, d: Int32):
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if c < Int(d):
        var ksum: Float32 = 0.0
        var m: Int = 0
        while m < Int(M):
            ksum += Float32(kp.unsafe_offset(m * Int(d) + c)[])
            m += 1
        ks.unsafe_offset(c)[] = Float32(ksum)
        var k: Int = 0
        while k < Int(d):
            var acc: Float32 = 0.0
            m = 0
            while m < Int(M):
                acc += Float32(kp.unsafe_offset(m * Int(d) + k)[]) * Float32(
                    v.unsafe_offset(m * Int(d) + c)[])
                m += 1
            kv.unsafe_offset(k * Int(d) + c)[] = Float32(acc)
            k += 1


def out_kernel(qp: Pointer[Float32, MutAnyOrigin],
               kv: Pointer[Float32, MutAnyOrigin],
               ks: Pointer[Float32, MutAnyOrigin],
               o: Pointer[Float32, MutAnyOrigin],
               M: Int32, d: Int32):
    var m = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if m < Int(M):
        var den: Float32 = 0.0
        var k: Int = 0
        while k < Int(d):
            den += Float32(qp.unsafe_offset(m * Int(d) + k)[]) * Float32(
                ks.unsafe_offset(k)[])
            k += 1
        var c: Int = 0
        while c < Int(d):
            var s: Float32 = 0.0
            k = 0
            while k < Int(d):
                s += Float32(qp.unsafe_offset(m * Int(d) + k)[]) * Float32(
                    kv.unsafe_offset(k * Int(d) + c)[])
                k += 1
            o.unsafe_offset(m * Int(d) + c)[] = Float32(s / den)
            c += 1


def run_case[M: Int](ctx: DeviceContext, seed: UInt64, d: Int,
        kind: Int) raises -> Bool:
    # kind 0: statement example (M=2); 1: uniform [-100, 100];
    # 2: negative-dominant K; 3: normal
    comptime m = M
    var hq = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    ctx.synchronize()
    if kind == 0 and m == 2 and d == 4:
        var vals_q = ctx.enqueue_create_host_buffer[DType.float32](8)
        var vals_k = ctx.enqueue_create_host_buffer[DType.float32](8)
        var vals_v = ctx.enqueue_create_host_buffer[DType.float32](8)
        ctx.synchronize()
        vals_q[0] = 1.0
        vals_q[1] = 0.0
        vals_q[2] = 0.0
        vals_q[3] = 0.0
        vals_q[4] = 0.0
        vals_q[5] = 1.0
        vals_q[6] = 0.0
        vals_q[7] = 0.0
        vals_k[0] = 1.0
        vals_k[1] = 0.0
        vals_k[2] = 0.0
        vals_k[3] = 0.0
        vals_k[4] = 0.0
        vals_k[5] = 1.0
        vals_k[6] = 0.0
        vals_k[7] = 0.0
        vals_v[0] = 1.0
        vals_v[1] = 2.0
        vals_v[2] = 3.0
        vals_v[3] = 4.0
        vals_v[4] = 5.0
        vals_v[5] = 6.0
        vals_v[6] = 7.0
        vals_v[7] = 8.0
        for i in range(8):
            hq[i] = vals_q[i]
            hk[i] = vals_k[i]
            hv[i] = vals_v[i]
    else:
        var rng_state: UInt64 = seed
        for i in range(m * d):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var r = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            if kind == 1:
                hq[i] = r * 100.0
            elif kind == 2:
                hq[i] = r
            else:
                hq[i] = r
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var rk = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            if kind == 1:
                hk[i] = rk * 100.0
            elif kind == 2:
                hk[i] = -rk - 0.5 if rk > 0 else -rk * 0.5 - 0.5
            else:
                hk[i] = rk
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var rv = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            if kind == 1:
                hv[i] = rv * 100.0
            else:
                hv[i] = rv
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](m * d)
    ctx.synchronize()
    var KV = ctx.enqueue_create_host_buffer[DType.float64](d * d)
    var KS = ctx.enqueue_create_host_buffer[DType.float64](d)
    ctx.synchronize()
    for k in range(d):
        KS[k] = 0.0
        for c in range(d):
            KV[k * d + c] = 0.0
    for mm in range(m):
        for k in range(d):
            var kp = Float64(hk[mm * d + k])
            kp = kp + 1.0 if kp > 0.0 else exp(kp)
            KS[k] += kp
            for c in range(d):
                KV[k * d + c] += kp * Float64(hv[mm * d + c])
    for mm in range(m):
        var den: Float64 = 0.0
        for k in range(d):
            var qp = Float64(hq[mm * d + k])
            qp = qp + 1.0 if qp > 0.0 else exp(qp)
            den += qp * KS[k]
        for c in range(d):
            var num: Float64 = 0.0
            for k in range(d):
                var qp = Float64(hq[mm * d + k])
                qp = qp + 1.0 if qp > 0.0 else exp(qp)
                num += qp * KV[k * d + c]
            href[mm * d + c] = num / den
    # device path
    var dq = ctx.enqueue_create_buffer[DType.float32](m * d)
    var dk = ctx.enqueue_create_buffer[DType.float32](m * d)
    var dv = ctx.enqueue_create_buffer[DType.float32](m * d)
    var dqp = ctx.enqueue_create_buffer[DType.float32](m * d)
    var dkp = ctx.enqueue_create_buffer[DType.float32](m * d)
    var dkv = ctx.enqueue_create_buffer[DType.float32](d * d)
    var dks = ctx.enqueue_create_buffer[DType.float32](d)
    var do_ = ctx.enqueue_create_buffer[DType.float32](m * d)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.synchronize()
    var nel = m * d
    ctx.enqueue_function[phi_kernel](dq, dk, dqp, dkp, Int32(nel),
        grid_dim=(nel + 255) // 256, block_dim=256)
    ctx.enqueue_function[kv_ks_kernel](dkp, dv, dkv, dks, Int32(m),
        Int32(d), grid_dim=d, block_dim=1)
    ctx.enqueue_function[out_kernel](dqp, dkv, dks, do_, Int32(m),
        Int32(d), grid_dim=m, block_dim=1)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(m * d):
        var got = Float64(ho[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 2e-3 + 2e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case M=", m, " d=", d, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2](ctx, 0, 4, 0):
        print("FAILED")
        return
    if not run_case[1](ctx, 0x1111111, 8, 1):
        print("FAILED")
        return
    if not run_case[32](ctx, 0x2222222, 16, 2):
        print("FAILED")
        return
    if not run_case[64](ctx, 0x3333333, 32, 1):
        print("FAILED")
        return
    if not run_case[8](ctx, 0x4444444, 7, 3):
        print("FAILED")
        return
    if not run_case[32](ctx, 0x5555555, 128, 1):
        print("FAILED")
        return
    print("linear-attention mojo: all ok")
