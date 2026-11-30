# Multi-head cross-attention (LeetGPU #26, hard) — Modular Mojo GPU
# kernel on the GB10. Non-causal SDPA: Q (M,H,D) attends to ALL K/V
# (N,H,D), layout (position, head, dim) — element [p,h,d] at
# ((p*H+h)*D + d), so per-head Q/KV rows both stride H*D with column
# offset h*D. One THREAD per (head, query row) via a flat
# (H*M)-thread grid; two-pass softmax over the FULL key range (no
# causal mask, M != N): rowmax pass, denominator pass (its OWN pass —
# the #80 dsum-scope lesson), then the output pass per d element with
# scores recomputed. fp64 accumulation. Odd D supported (scalar fold).
# Mojo 1.2.0, max.gpu.
from std.math import ceildiv, exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def attn_kernel(q: Pointer[Float32, MutAnyOrigin],
                k: Pointer[Float32, MutAnyOrigin],
                v: Pointer[Float32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                M: Int32, N: Int32, H: Int32, HD: Int32, D: Int32,
                scale: Float32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var hd = t // Int(M)          # flat (head, query row) decode
    var m = t % Int(M)
    # guard on the HEAD COUNT (bogus hd >= H threads would race-write
    # other rows' outputs — the batch-axis guard lesson, attention form)
    if hd < Int(H):
        var off = hd * Int(D)
        var qrow = Int(m) * Int(HD) + off
        # pass 1: row max over all N keys
        var mx: Float64 = -1e30
        var n: Int = 0
        while n < Int(N):
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < Int(D):
                acc += Float64(q.unsafe_offset(qrow + e)[]) * Float64(
                    k.unsafe_offset(Int(n) * Int(HD) + off + e)[])
                e += 1
            var sc = acc * Float64(scale)
            if sc > mx:
                mx = sc
            n += 1
        # pass 2: denominator (own pass)
        var dsum: Float64 = 0.0
        n = 0
        while n < Int(N):
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < Int(D):
                acc += Float64(q.unsafe_offset(qrow + e)[]) * Float64(
                    k.unsafe_offset(Int(n) * Int(HD) + off + e)[])
                e += 1
            dsum += exp(acc * Float64(scale) - mx)
            n += 1
        # pass 3: output per d element
        var e: Int = 0
        while e < Int(D):
            var acc: Float64 = 0.0
            n = 0
            while n < Int(N):
                var acc2: Float64 = 0.0
                var ee: Int = 0
                while ee < Int(D):
                    acc2 += Float64(q.unsafe_offset(qrow + ee)[]) * Float64(
                        k.unsafe_offset(Int(n) * Int(HD) + off + ee)[])
                    ee += 1
                acc += exp(acc2 * Float64(scale) - mx) * Float64(
                    v.unsafe_offset(Int(n) * Int(HD) + off + e)[])
                n += 1
            o.unsafe_offset(qrow + e)[] = Float32(acc / dsum)
            e += 1


def run_case(ctx: DeviceContext, seed: UInt64, M: Int, N: Int, H: Int,
        D: Int, kind: Int) raises -> Bool:
    # kind 0: statement example; 1: LCG random
    var qn = M * H * D
    var kn = N * H * D
    var hq = ctx.enqueue_create_host_buffer[DType.float32](qn)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](kn)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](kn)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](qn)
    ctx.synchronize()
    if kind == 0 and M == 2 and N == 3 and H == 2 and D == 2:
        # layout (pos, head, dim) flattened
        var vals_q = ctx.enqueue_create_host_buffer[DType.float32](8)
        var vals_k = ctx.enqueue_create_host_buffer[DType.float32](12)
        var vals_v = ctx.enqueue_create_host_buffer[DType.float32](12)
        ctx.synchronize()
        vals_q[0] = 1.0
        vals_q[1] = 0.0
        vals_q[2] = 0.0
        vals_q[3] = 1.0
        vals_q[4] = 0.0
        vals_q[5] = 1.0
        vals_q[6] = 1.0
        vals_q[7] = 0.0
        vals_k[0] = 1.0
        vals_k[1] = 0.0
        vals_k[2] = 0.0
        vals_k[3] = 1.0
        vals_k[4] = 0.0
        vals_k[5] = 1.0
        vals_k[6] = 1.0
        vals_k[7] = 0.0
        vals_k[8] = 1.0
        vals_k[9] = 1.0
        vals_k[10] = 1.0
        vals_k[11] = 1.0
        vals_v[0] = 1.0
        vals_v[1] = 2.0
        vals_v[2] = 7.0
        vals_v[3] = 8.0
        vals_v[4] = 3.0
        vals_v[5] = 4.0
        vals_v[6] = 9.0
        vals_v[7] = 10.0
        vals_v[8] = 5.0
        vals_v[9] = 6.0
        vals_v[10] = 11.0
        vals_v[11] = 12.0
        for i in range(8):
            hq[i] = vals_q[i]
        for i in range(12):
            hk[i] = vals_k[i]
            hv[i] = vals_v[i]
    else:
        var rng_state: UInt64 = seed
        for i in range(qn):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hq[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(kn):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hk[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hv[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference (per head, per query row)
    var href = ctx.enqueue_create_host_buffer[DType.float64](qn)
    ctx.synchronize()
    var scale = 1.0 / sqrt(Float64(D))
    for h in range(H):
        var off = h * D
        for m in range(M):
            var qrow = m * H * D + off
            var mx: Float64 = -1e30
            for n in range(N):
                var acc: Float64 = 0.0
                for e in range(D):
                    acc += Float64(hq[qrow + e]) * Float64(
                        hk[n * H * D + off + e])
                var sc = acc * scale
                if sc > mx:
                    mx = sc
            var z: Float64 = 0.0
            for n in range(N):
                var acc: Float64 = 0.0
                for e in range(D):
                    acc += Float64(hq[qrow + e]) * Float64(
                        hk[n * H * D + off + e])
                z += exp(acc * scale - mx)
            for e in range(D):
                var acc2: Float64 = 0.0
                for n in range(N):
                    var acc3: Float64 = 0.0
                    for ee in range(D):
                        acc3 += Float64(hq[qrow + ee]) * Float64(
                            hk[n * H * D + off + ee])
                    acc2 += exp(acc3 * scale - mx) * Float64(
                        hv[n * H * D + off + e])
                href[qrow + e] = acc2 / z
    var dq = ctx.enqueue_create_buffer[DType.float32](qn)
    var dk = ctx.enqueue_create_buffer[DType.float32](kn)
    var dv = ctx.enqueue_create_buffer[DType.float32](kn)
    var do_ = ctx.enqueue_create_buffer[DType.float32](qn)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.synchronize()
    var nthreads = H * M
    ctx.enqueue_function[attn_kernel](dq, dk, dv, do_, Int32(M), Int32(N),
        Int32(H), Int32(H * D), Int32(D), Float32(scale),
        grid_dim=ceildiv(nthreads, 256), block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(qn):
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
    print("case M=", M, " N=", N, " H=", H, " D=", D, " ok (bad ", bad,
        ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case(ctx, 0, 2, 3, 2, 2, 0):
        print("FAILED")
        return
    if not run_case(ctx, 0x1111111, 1, 1, 2, 4, 1):
        print("FAILED")
        return
    if not run_case(ctx, 0x2222222, 8, 16, 2, 7, 1):
        print("FAILED")
        return
    if not run_case(ctx, 0x3333333, 4, 8, 8, 32, 1):
        print("FAILED")
        return
    if not run_case(ctx, 0x4444444, 16, 32, 2, 64, 1):
        print("FAILED")
        return
    print("multi-head-cross-attention mojo: all ok")
