# Paged KV-Cache Attention (LeetGPU #86) — Modular Mojo GPU kernel on
# the GB10. Decode attention over a paged KV cache: one THREAD per
# (sequence, head) — two-pass softmax (rowmax pass then output pass)
# over the sequence's context, gathering K/V via the block table
# (token t -> K_cache[block_table[s, t//B], t%B, h, :]). fp64
# accumulation; no atomics (one owner per output row). Int32 table
# entries cast to Int at every index site (Mojo 1.2 rule). Mojo 1.2.0,
# max.gpu.
from std.math import ceildiv, exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def rowmax_kernel(q: Pointer[Float32, MutAnyOrigin],
                  kc: Pointer[Float32, MutAnyOrigin],
                  bt: Pointer[Int32, MutAnyOrigin],
                  cl: Pointer[Int32, MutAnyOrigin],
                  mx: Pointer[Float32, MutAnyOrigin],
                  H: Int32, D: Int32, B: Int32, MB: Int32):
    var s = Int(block_idx.x)
    var h = Int(block_idx.y) * Int(block_dim.x) + Int(thread_idx.x)
    if h < Int(H):
        var L = Int(cl.unsafe_offset(s)[])
        var scale = 1.0 / sqrt(Float64(D))
        var m: Float64 = -1e30
        var t: Int = 0
        while t < L:
            var phys = Int(bt.unsafe_offset(s * Int(MB) + t // Int(B))[])
            var base = ((phys * Int(B) + t % Int(B)) * Int(H) + h) * Int(D)
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < Int(D):
                acc += Float64(q.unsafe_offset((s * Int(H) + h) * Int(D) + e)[]) * Float64(kc.unsafe_offset(base + e)[])
                e += 1
            var sc = acc * scale
            if sc > m:
                m = sc
            t += 1
        mx.unsafe_offset(s * Int(H) + h)[] = Float32(m)


def attn_kernel(q: Pointer[Float32, MutAnyOrigin],
                kc: Pointer[Float32, MutAnyOrigin],
                vc: Pointer[Float32, MutAnyOrigin],
                bt: Pointer[Int32, MutAnyOrigin],
                cl: Pointer[Int32, MutAnyOrigin],
                mx: Pointer[Float32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                H: Int32, D: Int32, B: Int32, MB: Int32):
    var s = Int(block_idx.x)
    var h = Int(block_idx.y) * Int(block_dim.x) + Int(thread_idx.x)
    if h < Int(H):
        var L = Int(cl.unsafe_offset(s)[])
        var scale = 1.0 / sqrt(Float64(D))
        var m = Float64(mx.unsafe_offset(s * Int(H) + h)[])
        var dsum: Float64 = 0.0
        var t: Int = 0
        while t < L:
            var phys = Int(bt.unsafe_offset(s * Int(MB) + t // Int(B))[])
            var base = ((phys * Int(B) + t % Int(B)) * Int(H) + h) * Int(D)
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < Int(D):
                acc += Float64(q.unsafe_offset((s * Int(H) + h) * Int(D) + e)[]) * Float64(kc.unsafe_offset(base + e)[])
                e += 1
            dsum += exp(acc * scale - m)
            t += 1
        # output pass: accumulate softmax-weighted V per d element
        var e: Int = 0
        while e < Int(D):
            var acc: Float64 = 0.0
            t = 0
            while t < L:
                var phys = Int(bt.unsafe_offset(s * Int(MB) + t // Int(B))[])
                var base = ((phys * Int(B) + t % Int(B)) * Int(H) + h) * Int(D)
                var sc: Float64 = 0.0
                var ee: Int = 0
                while ee < Int(D):
                    sc += Float64(q.unsafe_offset((s * Int(H) + h) * Int(D) + ee)[]) * Float64(kc.unsafe_offset(base + ee)[])
                    ee += 1
                acc += exp(sc * scale - m) * Float64(vc.unsafe_offset(base + e)[])
                t += 1
            o.unsafe_offset((s * Int(H) + h) * Int(D) + e)[] = Float32(acc / dsum)
            e += 1


def run_case[batch: Int, H: Int, D: Int, B: Int, ctx: Int](
        ctx_dev: DeviceContext, seed: UInt64) raises -> Bool:
    comptime mb = (ctx + B - 1) // B
    comptime pool = batch * mb + 2
    comptime nq = batch * H * D
    comptime nkv = pool * B * H * D
    var hq = ctx_dev.enqueue_create_host_buffer[DType.float32](nq)
    var hk = ctx_dev.enqueue_create_host_buffer[DType.float32](nkv)
    var hv = ctx_dev.enqueue_create_host_buffer[DType.float32](nkv)
    var hbt = ctx_dev.enqueue_create_host_buffer[DType.int32](batch * mb)
    var hcl = ctx_dev.enqueue_create_host_buffer[DType.int32](batch)
    var ho = ctx_dev.enqueue_create_host_buffer[DType.float32](nq)
    ctx_dev.synchronize()
    var rng_state: UInt64 = seed
    for i in range(nq):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hq[i] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
    for i in range(nkv):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hk[i] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hv[i] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
    # block table: distinct physical blocks per sequence (rotated for
    # scatter; rotation keeps it deterministic and collision-free)
    var p: Int = 0
    for s in range(batch):
        for j in range(mb):
            hbt[s * mb + j] = Int32((p + j * 7 + 3) % pool)
        p += mb
    for s in range(batch):
        hcl[s] = Int32(ctx)
    # fp64 host reference
    var href = ctx_dev.enqueue_create_host_buffer[DType.float64](nq)
    ctx_dev.synchronize()
    var scale = 1.0 / sqrt(Float64(D))
    for s in range(batch):
        for h in range(H):
            var m: Float64 = -1e30
            for t in range(ctx):
                var phys = Int(hbt[s * mb + t // B])
                var base = ((phys * B + t % B) * H + h) * D
                var acc: Float64 = 0.0
                for e in range(D):
                    acc += Float64(hq[(s * H + h) * D + e]) * Float64(hk[base + e])
                var sc = acc * scale
                if sc > m:
                    m = sc
            var dsum: Float64 = 0.0
            for t in range(ctx):
                var phys = Int(hbt[s * mb + t // B])
                var base = ((phys * B + t % B) * H + h) * D
                var acc: Float64 = 0.0
                for e in range(D):
                    acc += Float64(hq[(s * H + h) * D + e]) * Float64(hk[base + e])
                dsum += exp(acc * scale - m)
            for e in range(D):
                var acc: Float64 = 0.0
                for t in range(ctx):
                    var phys = Int(hbt[s * mb + t // B])
                    var base = ((phys * B + t % B) * H + h) * D
                    var sc: Float64 = 0.0
                    for ee in range(D):
                        sc += Float64(hq[(s * H + h) * D + ee]) * Float64(hk[base + ee])
                    acc += exp(sc * scale - m) * Float64(hv[base + e])
                href[(s * H + h) * D + e] = acc / dsum
    var dq = ctx_dev.enqueue_create_buffer[DType.float32](nq)
    var dk = ctx_dev.enqueue_create_buffer[DType.float32](nkv)
    var dv = ctx_dev.enqueue_create_buffer[DType.float32](nkv)
    var dbt = ctx_dev.enqueue_create_buffer[DType.int32](batch * mb)
    var dcl = ctx_dev.enqueue_create_buffer[DType.int32](batch)
    var do_ = ctx_dev.enqueue_create_buffer[DType.float32](nq)
    var dm = ctx_dev.enqueue_create_buffer[DType.float32](batch * H)
    ctx_dev.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx_dev.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx_dev.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx_dev.enqueue_copy(dst_buf=dbt, src_buf=hbt)
    ctx_dev.enqueue_copy(dst_buf=dcl, src_buf=hcl)
    ctx_dev.synchronize()
    comptime nbh = ceildiv(H, 256)
    ctx_dev.enqueue_function[rowmax_kernel](dq, dk, dbt, dcl, dm, Int32(H),
        Int32(D), Int32(B), Int32(mb), grid_dim=(batch, nbh), block_dim=256)
    ctx_dev.enqueue_function[attn_kernel](dq, dk, dv, dbt, dcl, dm, do_,
        Int32(H), Int32(D), Int32(B), Int32(mb), grid_dim=(batch, nbh),
        block_dim=256)
    ctx_dev.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx_dev.synchronize()
    var bad = 0
    for i in range(nq):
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
    print("case b=", batch, " h=", H, " D=", D, " B=", B, " ctx=", ctx,
          " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var dev = DeviceContext()
    if not run_case[1, 1, 4, 2, 2](dev, 0x1111111):
        print("FAILED")
        return
    if not run_case[1, 2, 8, 4, 4](dev, 0x2222222):
        print("FAILED")
        return
    if not run_case[3, 2, 8, 4, 6](dev, 0x3333333):
        print("FAILED")
        return
    if not run_case[4, 4, 32, 16, 64](dev, 0x4444444):
        print("FAILED")
        return
    if not run_case[2, 4, 32, 16, 30](dev, 0x5555555):
        print("FAILED")
        return
    print("paged-attention mojo: all ok")
