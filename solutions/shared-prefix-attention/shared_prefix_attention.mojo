# Shared-Prefix Cascade Attention (LeetGPU #88) — Modular Mojo GPU
# kernel on the GB10. One THREAD per (b, h, suffix query i): two-pass
# softmax over the concatenated key set — rowmax pass over prefix keys
# [0, P) (shared, Kp/Vp indexed by head) then causal suffix keys
# [0, i], then denominator pass and the output pass per d element with
# scores recomputed (the GQA #80 dsum-scope discipline: denominator in
# its own pass). fp64 accumulation. Mojo 1.2.0, max.gpu.
from std.math import ceildiv, exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def attn_kernel(q: Pointer[Float32, MutAnyOrigin],
                kp: Pointer[Float32, MutAnyOrigin],
                vp: Pointer[Float32, MutAnyOrigin],
                ks: Pointer[Float32, MutAnyOrigin],
                vs: Pointer[Float32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                B: Int32, H: Int32, P: Int32, L: Int32, D: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    # decode (b, h, i) from the flat query index
    var LH = Int(L) * Int(H)
    var b = t // LH
    var rem = t % LH
    var h = rem // Int(L)
    var i = rem % Int(L)
    if t < Int(B) * LH:
        var scale = 1.0 / sqrt(Float64(D))
        var qbase = ((b * Int(H) + h) * Int(L) + i) * Int(D)
        var kpbase = h * Int(P) * Int(D)
        var vpbase = h * Int(P) * Int(D)
        var ksbase = (b * Int(H) + h) * Int(L) * Int(D)
        var nkeys = Int(P) + i + 1
        # pass 1: row max over prefix keys [0, P) then suffix [0, i]
        var m: Float64 = -1e30
        var j: Int = 0
        while j < nkeys:
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < Int(D):
                var kv: Float64
                if j < Int(P):
                    kv = Float64(kp.unsafe_offset(kpbase + j * Int(D) + e)[])
                else:
                    kv = Float64(ks.unsafe_offset(
                        ksbase + (j - Int(P)) * Int(D) + e)[])
                acc += Float64(q.unsafe_offset(qbase + e)[]) * kv
                e += 1
            var sc = acc * scale
            if sc > m:
                m = sc
            j += 1
        # pass 2: denominator (its own pass)
        var dsum: Float64 = 0.0
        j = 0
        while j < nkeys:
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < Int(D):
                var kv: Float64
                if j < Int(P):
                    kv = Float64(kp.unsafe_offset(kpbase + j * Int(D) + e)[])
                else:
                    kv = Float64(ks.unsafe_offset(
                        ksbase + (j - Int(P)) * Int(D) + e)[])
                acc += Float64(q.unsafe_offset(qbase + e)[]) * kv
                e += 1
            dsum += exp(acc * scale - m)
            j += 1
        # pass 3: output per d element
        var e: Int = 0
        while e < Int(D):
            var acc: Float64 = 0.0
            j = 0
            while j < nkeys:
                var acc2: Float64 = 0.0
                var ee: Int = 0
                while ee < Int(D):
                    var kv: Float64
                    if j < Int(P):
                        kv = Float64(kp.unsafe_offset(
                            kpbase + j * Int(D) + ee)[])
                    else:
                        kv = Float64(ks.unsafe_offset(
                            ksbase + (j - Int(P)) * Int(D) + ee)[])
                    acc2 += Float64(q.unsafe_offset(qbase + ee)[]) * kv
                    ee += 1
                var vv: Float64
                if j < Int(P):
                    vv = Float64(vp.unsafe_offset(
                        vpbase + j * Int(D) + e)[])
                else:
                    vv = Float64(vs.unsafe_offset(
                        ksbase + (j - Int(P)) * Int(D) + e)[])
                acc += exp(acc2 * scale - m) * vv
                j += 1
            o.unsafe_offset(qbase + e)[] = Float32(acc / dsum)
            e += 1


def run_case[B: Int, H: Int, P: Int, L: Int, D: Int](ctx: DeviceContext,
        seed: UInt64, kind: Int) raises -> Bool:
    comptime nq = B * H * L * D
    comptime nkv_p = H * P * D
    comptime nkv_s = B * H * L * D
    var hq = ctx.enqueue_create_host_buffer[DType.float32](nq)
    var hkp = ctx.enqueue_create_host_buffer[DType.float32](nkv_p)
    var hvp = ctx.enqueue_create_host_buffer[DType.float32](nkv_p)
    var hks = ctx.enqueue_create_host_buffer[DType.float32](nkv_s)
    var hvs = ctx.enqueue_create_host_buffer[DType.float32](nkv_s)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](nq)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    var i: Int = 0
    while i < nq:
        if kind == 1:
            hq[i] = 0.0
            hks[i] = 0.0
            hvs[i] = 0.0
        elif kind == 2:
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hq[i] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hks[i] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hvs[i] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
        else:
            hq[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hks[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hvs[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        i += 1
    i = 0
    while i < nkv_p:
        if kind == 1:
            hkp[i] = 0.0
            hvp[i] = 0.0
        elif kind == 2:
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hkp[i] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hvp[i] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
        else:
            hkp[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hvp[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        i += 1
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](nq)
    ctx.synchronize()
    var scale = 1.0 / sqrt(Float64(D))
    for b in range(B):
        for h in range(H):
            for q_i in range(L):
                var nkeys = P + q_i + 1
                var qbase = ((b * H + h) * L + q_i) * D
                var m: Float64 = -1e30
                for j in range(nkeys):
                    var acc: Float64 = 0.0
                    for e in range(D):
                        var kv: Float64
                        if j < P:
                            kv = Float64(hkp[(h * P + j) * D + e])
                        else:
                            kv = Float64(hks[((b * H + h) * L +
                                              (j - P)) * D + e])
                        acc += Float64(hq[qbase + e]) * kv
                    var sc = acc * scale
                    if sc > m:
                        m = sc
                var dsum: Float64 = 0.0
                for j in range(nkeys):
                    var acc: Float64 = 0.0
                    for e in range(D):
                        var kv: Float64
                        if j < P:
                            kv = Float64(hkp[(h * P + j) * D + e])
                        else:
                            kv = Float64(hks[((b * H + h) * L +
                                              (j - P)) * D + e])
                        acc += Float64(hq[qbase + e]) * kv
                    dsum += exp(acc * scale - m)
                for e in range(D):
                    var acc: Float64 = 0.0
                    for j in range(nkeys):
                        var acc2: Float64 = 0.0
                        for ee in range(D):
                            var kv: Float64
                            if j < P:
                                kv = Float64(hkp[(h * P + j) * D + ee])
                            else:
                                kv = Float64(hks[((b * H + h) * L +
                                                  (j - P)) * D + ee])
                            acc2 += Float64(hq[qbase + ee]) * kv
                        var vv: Float64
                        if j < P:
                            vv = Float64(hvp[(h * P + j) * D + e])
                        else:
                            vv = Float64(hvs[((b * H + h) * L +
                                              (j - P)) * D + e])
                        acc += exp(acc2 * scale - m) * vv
                    href[qbase + e] = acc / dsum
    var dq = ctx.enqueue_create_buffer[DType.float32](nq)
    var dkp = ctx.enqueue_create_buffer[DType.float32](nkv_p)
    var dvp = ctx.enqueue_create_buffer[DType.float32](nkv_p)
    var dks = ctx.enqueue_create_buffer[DType.float32](nkv_s)
    var dvs = ctx.enqueue_create_buffer[DType.float32](nkv_s)
    var do_ = ctx.enqueue_create_buffer[DType.float32](nq)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dkp, src_buf=hkp)
    ctx.enqueue_copy(dst_buf=dvp, src_buf=hvp)
    ctx.enqueue_copy(dst_buf=dks, src_buf=hks)
    ctx.enqueue_copy(dst_buf=dvs, src_buf=hvs)
    ctx.synchronize()
    comptime nthreads = B * H * L
    comptime ntb = ceildiv(nthreads, 256)
    ctx.enqueue_function[attn_kernel](dq, dkp, dvp, dks, dvs, do_,
        Int32(B), Int32(H), Int32(P), Int32(L), Int32(D), grid_dim=ntb,
        block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(nq):
        var got = Float64(ho[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-4 + 1e-4 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case B=", B, " H=", H, " P=", P, " L=", L, " D=", D,
          " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 1, 2, 2, 2](ctx, 0x1111111, 2):
        print("FAILED")
        return
    if not run_case[4, 2, 16, 1, 8](ctx, 0x2222222, 0):
        print("FAILED")
        return
    if not run_case[2, 2, 0, 5, 4](ctx, 0x3333333, 0):
        print("FAILED")
        return
    if not run_case[3, 2, 7, 6, 16](ctx, 0x4444444, 1):
        print("FAILED")
        return
    if not run_case[4, 4, 256, 64, 64](ctx, 0x5555555, 0):
        print("FAILED")
        return
    print("shared-prefix-attention mojo: all ok")
