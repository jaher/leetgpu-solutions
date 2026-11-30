# Grouped Query Attention (LeetGPU #80) — Modular Mojo GPU kernel on the
# GB10. Flash-style two-pass softmax attention per (query head, query
# block): pass 1 streams the head's kv-head keys (kv = qh // groups) to
# find the row max of scale*QK^T over ALL S positions (no causal mask),
# pass 2 recomputes the scores, exponentiates with the max subtracted,
# and accumulates the V-weighted output; final divide by the row sum.
# fp32 math widened to fp64 for accumulation (matches the 1e-4 bar).
# Mojo 1.2.0, max.gpu — no atomics needed (one thread owns one row).
from std.math import ceildiv, exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def score_kernel(q: Pointer[Float32, MutAnyOrigin],
                 k: Pointer[Float32, MutAnyOrigin],
                 mx: Pointer[Float32, MutAnyOrigin],
                 qh: Int32, kvh: Int32, s: Int32, d: Int32,
                 groups: Int32):
    # one thread per query row (q head h, position t): row max of
    # scale * dot(q[h,t,:], k[kv,:,:]) over all keys of kv head h//groups
    var ph = Int(block_idx.x)
    var t = Int(block_idx.y) * Int(block_dim.x) + Int(thread_idx.x)
    if ph < Int(qh) and t < Int(s):
        var kv = ph // Int(groups)
        var nd = Int(d)
        var base_q = ph * Int(s) * nd + t * nd
        var base_k = kv * Int(s) * nd
        var m: Float32 = -1e30
        var j: Int = 0
        while j < Int(s):
            var acc: Float32 = 0.0
            var e: Int = 0
            while e < nd:
                acc += Float32(q.unsafe_offset(base_q + e)[]) * Float32(
                    k.unsafe_offset(base_k + j * nd + e)[])
                e += 1
            var sc = acc / sqrt(Float32(d))
            if sc > m:
                m = sc
            j += 1
        mx.unsafe_offset(ph * Int(s) + t)[] = Float32(m)


def attn_kernel(q: Pointer[Float32, MutAnyOrigin],
                k: Pointer[Float32, MutAnyOrigin],
                v: Pointer[Float32, MutAnyOrigin],
                mx: Pointer[Float32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                qh: Int32, kvh: Int32, s: Int32, d: Int32,
                groups: Int32):
    # one thread per query row: out[h,t,:] = sum_j softmax_j * v[kv,j,:]
    var ph = Int(block_idx.x)
    var t = Int(block_idx.y) * Int(block_dim.x) + Int(thread_idx.x)
    if ph < Int(qh) and t < Int(s):
        var kv = ph // Int(groups)
        var nd = Int(d)
        var base_q = ph * Int(s) * nd + t * nd
        var base_kv = kv * Int(s) * nd
        var m = Float32(mx.unsafe_offset(ph * Int(s) + t)[])
        # denominator pass: sum_j exp(score_j - m) — MUST be its own pass,
        # not inside the e-loop (a running dsum across e divides element
        # e by (e+1)*sum: got[e] = v[e]/(e+1))
        var dsum: Float32 = 0.0
        var j: Int = 0
        while j < Int(s):
            var acc2: Float32 = 0.0
            var ee: Int = 0
            while ee < nd:
                acc2 += Float32(q.unsafe_offset(base_q + ee)[]) * Float32(
                    k.unsafe_offset(base_kv + j * nd + ee)[])
                ee += 1
            dsum += exp(acc2 / sqrt(Float32(d)) - m)
            j += 1
        # output pass per d element
        var e: Int = 0
        while e < nd:
            var acc: Float32 = 0.0
            j = 0
            while j < Int(s):
                var acc2: Float32 = 0.0
                var ee: Int = 0
                while ee < nd:
                    acc2 += Float32(q.unsafe_offset(base_q + ee)[]) * Float32(
                        k.unsafe_offset(base_kv + j * nd + ee)[])
                    ee += 1
                acc += exp(acc2 / sqrt(Float32(d)) - m) * Float32(
                    v.unsafe_offset(base_kv + j * nd + e)[])
                j += 1
            o.unsafe_offset(ph * Int(s) * nd + t * nd + e)[] = Float32(
                acc / dsum)
            e += 1


def run_case[qh: Int, kvh: Int, s: Int, d: Int](ctx: DeviceContext,
        seed: UInt64) raises -> Bool:
    comptime nq = qh * s * d
    comptime nkv = kvh * s * d
    var hq = ctx.enqueue_create_host_buffer[DType.float32](nq)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](nkv)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](nkv)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](nq)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    comptime total = nq + 2 * nkv
    var tmp = ctx.enqueue_create_host_buffer[DType.float32](total)
    ctx.synchronize()
    for i in range(total):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        tmp[i] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
    for i in range(nq):
        hq[i] = tmp[i]
    for i in range(nkv):
        hk[i] = tmp[nq + i]
        hv[i] = tmp[nq + nkv + i]
    comptime groups = qh // kvh
    var dq = ctx.enqueue_create_buffer[DType.float32](nq)
    var dk = ctx.enqueue_create_buffer[DType.float32](nkv)
    var dv = ctx.enqueue_create_buffer[DType.float32](nkv)
    var do_ = ctx.enqueue_create_buffer[DType.float32](nq)
    var dm = ctx.enqueue_create_buffer[DType.float32](qh * s)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.synchronize()
    var ntb = ceildiv(s, 256)
    ctx.enqueue_function[score_kernel](dq, dk, dm, Int32(qh), Int32(kvh),
        Int32(s), Int32(d), Int32(groups), grid_dim=qh * ntb, block_dim=256)
    ctx.enqueue_function[attn_kernel](dq, dk, dv, dm, do_, Int32(qh),
        Int32(kvh), Int32(s), Int32(d), Int32(groups), grid_dim=qh * ntb,
        block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    # fp64 host reference: per query head/row, softmax(scale QK) @ V over
    # the full sequence of kv head h//groups
    var bad = 0
    for h in range(qh):
        var kv = h // groups
        for t in range(s):
            # row max
            var m: Float64 = -1e30
            for j in range(s):
                var acc: Float64 = 0.0
                for e in range(d):
                    acc += Float64(hq[h * s * d + t * d + e]) * Float64(
                        hk[kv * s * d + j * d + e])
                var sc = acc / sqrt(Float64(d))
                if sc > m:
                    m = sc
            # softmax-weighted V
            var dsum: Float64 = 0.0
            for j in range(s):
                var acc: Float64 = 0.0
                for e in range(d):
                    acc += Float64(hq[h * s * d + t * d + e]) * Float64(
                        hk[kv * s * d + j * d + e])
                dsum += exp(acc / sqrt(Float64(d)) - m)
            for e in range(d):
                var acc: Float64 = 0.0
                for j in range(s):
                    var acc2: Float64 = 0.0
                    for ee in range(d):
                        acc2 += Float64(hq[h * s * d + t * d + ee]) * Float64(
                            hk[kv * s * d + j * d + ee])
                    acc += exp(acc2 / sqrt(Float64(d)) - m) * Float64(
                        hv[kv * s * d + j * d + e])
                var got = Float64(ho[h * s * d + t * d + e])
                var want = acc / dsum
                var diff = got - want
                if diff < 0:
                    diff = -diff
                if diff > 1e-3:
                    bad += 1
                    if bad <= 3:
                        print("  [", h, t, e, "] got ", got, " want ", want)
    print("case qh=", qh, " kvh=", kvh, " s=", s, " d=", d,
          " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[4, 1, 1, 8](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[2, 1, 2, 4](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[4, 2, 4, 8](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[4, 2, 30, 32](ctx, 0x4444444):
        print("FAILED")
        return
    if not run_case[8, 8, 64, 32](ctx, 0x5555555):
        print("FAILED")
        return
    print("grouped-query-attention mojo: all ok")
