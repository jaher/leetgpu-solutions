# Block-Sparse KV Selection Attention (LeetGPU #119, hard) — Modular
# Mojo GPU kernels on the GB10. Decode-step block-sparse attention:
# mean-pooled block keys scored by the unscaled query dot; top
# min(ns, nb) blocks via the stable-rank rule (#{sc' > sc} + #{b' < b,
# sc' == sc} < keep_n — deterministic ties toward smaller index);
# softmax attention over the union of selected positions, scale
# 1/sqrt(D).
# Kernels (fp64): pool (thread per (h, b)), select (thread per h,
# vector compare over the 256-block budget), attn (thread per h,
# two passes over S with the per-position block-selection test).
# Mojo 1.2.0, max.gpu.
from std.math import exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def pool_kernel2(k: Pointer[Float32, MutAnyOrigin],
                 kbar: Pointer[Float32, MutAnyOrigin],
                 S: Int32, D: Int32, bs: Int32, nb: Int32, H: Int32):
    # thread per (h, b, d): scalar fp64 fold over the block's positions
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(H) * Int(nb) * Int(D):
        var d = t % Int(D)
        var b = (t // Int(D)) % Int(nb)
        var h = t // (Int(nb) * Int(D))
        var lo = b * Int(bs)
        var hi = lo + Int(bs)
        if hi > Int(S):
            hi = Int(S)
        var acc: Float32 = 0.0
        var tt = lo
        while tt < hi:
            acc += Float32(k.unsafe_offset(
                (h * Int(S) + tt) * Int(D) + d)[])
            tt += 1
        kbar.unsafe_offset(t)[] = Float32(acc / Float32(hi - lo))


def select_kernel(q: Pointer[Float32, MutAnyOrigin],
                  kbar: Pointer[Float32, MutAnyOrigin],
                  sel: Pointer[Int32, MutAnyOrigin],
                  nb: Int32, D: Int32, ns: Int32, H: Int32):
    # thread per head: score all blocks, stable-rank keep test
    var h = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if h < Int(H):
        var n = Int(nb)
        var keep_n = Int(ns)
        var b: Int = 0
        while b < n:
            var sc: Float32 = 0.0
            var j: Int = 0
            while j < Int(D):
                sc += Float32(q.unsafe_offset(h * Int(D) + j)[]) * \
                    Float32(kbar.unsafe_offset(
                        (h * n + b) * Int(D) + j)[])
                j += 1
            # stable rank: #{b': sc' > sc} + #{b' < b : sc' == sc}
            var gt: Int = 0
            var eqlt: Int = 0
            var b2: Int = 0
            while b2 < n:
                var sc2: Float32 = 0.0
                j = 0
                while j < Int(D):
                    sc2 += Float32(q.unsafe_offset(h * Int(D) + j)[]) * \
                        Float32(kbar.unsafe_offset(
                            (h * n + b2) * Int(D) + j)[])
                    j += 1
                if sc2 > sc:
                    gt += 1
                elif sc2 == sc and b2 < b:
                    eqlt += 1
                b2 += 1
            if gt + eqlt < keep_n:
                sel.unsafe_offset(h * n + b)[] = 1
            else:
                sel.unsafe_offset(h * n + b)[] = 0
            b += 1


def attn_kernel(k: Pointer[Float32, MutAnyOrigin],
                v: Pointer[Float32, MutAnyOrigin],
                q: Pointer[Float32, MutAnyOrigin],
                sel: Pointer[Int32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                S: Int32, D: Int32, bs: Int32, nb: Int32, H: Int32):
    # thread per (h, d): two passes over S; each position tests its
    # block's selection bit
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(H) * Int(D):
        var h = t // Int(D)
        var d = t % Int(D)
        var inv_scale = 1.0 / sqrt(Float32(D))
        var mx: Float32 = -1e30
        var tt: Int = 0
        while tt < Int(S):
            var b = tt // Int(bs)
            if sel.unsafe_offset(h * Int(nb) + b)[] == 1:
                var dot: Float32 = 0.0
                var j: Int = 0
                while j < Int(D):
                    dot += Float32(q.unsafe_offset(h * Int(D) + j)[]) * \
                        Float32(k.unsafe_offset(
                            (h * Int(S) + tt) * Int(D) + j)[])
                    j += 1
                var sc = dot * inv_scale
                if sc > mx:
                    mx = sc
            tt += 1
        var z: Float32 = 0.0
        var acc: Float32 = 0.0
        tt = 0
        while tt < Int(S):
            var b = tt // Int(bs)
            if sel.unsafe_offset(h * Int(nb) + b)[] == 1:
                var dot: Float32 = 0.0
                var j: Int = 0
                while j < Int(D):
                    dot += Float32(q.unsafe_offset(h * Int(D) + j)[]) * \
                        Float32(k.unsafe_offset(
                            (h * Int(S) + tt) * Int(D) + j)[])
                    j += 1
                var w = exp(dot * inv_scale - mx)
                z += w
                acc += w * Float32(v.unsafe_offset(
                    (h * Int(S) + tt) * Int(D) + d)[])
            tt += 1
        o.unsafe_offset(t)[] = Float32(acc / z)


def run_case[Hn: Int, S: Int, D: Int](ctx: DeviceContext, seed: UInt64,
        bs: Int, ns: Int, kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random; 2: identical blocks (ties)
    comptime h_n = Hn
    comptime s_n = S
    comptime d_n = D
    var hq = ctx.enqueue_create_host_buffer[DType.float32](h_n * d_n)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](h_n * s_n * d_n)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](h_n * s_n * d_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](h_n * d_n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        hq[0] = 1.0
        hq[1] = 0.0
        hq[2] = 0.0
        hq[3] = 1.0
        for i in range(4):
            hk[i] = 1.0
            hk[4 + i] = 0.0
            hk[8 + i] = 1.0
            hk[12 + i] = 0.0
        hv[0] = 1.0
        hv[1] = 2.0
        hv[2] = 3.0
        hv[3] = 4.0
        hv[4] = 5.0
        hv[5] = 6.0
        hv[6] = 7.0
        hv[7] = 8.0
        for i in range(8):
            hv[8 + i] = hv[i]
    else:
        for i in range(h_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hq[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(h_n * s_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hk[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hv[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        if kind == 2:
            # per head, all blocks identical: replicate block 0
            for h in range(h_n):
                for t in range(s_n):
                    for j in range(d_n):
                        hk[(h * s_n + t) * d_n + j] = hk[(h * s_n) * d_n + j]
                        hv[(h * s_n + t) * d_n + j] = hv[(h * s_n) * d_n + j]
    # fp64 host reference (stable top-k + softmax over selected union)
    var rkbar = ctx.enqueue_create_host_buffer[DType.float64](h_n * 256 * d_n)
    var rsel = ctx.enqueue_create_host_buffer[DType.int32](h_n * 256)
    var rsc = ctx.enqueue_create_host_buffer[DType.float64](h_n * 256)
    var rref = ctx.enqueue_create_host_buffer[DType.float64](h_n * d_n)
    ctx.synchronize()
    var nb = (s_n + bs - 1) // bs
    for h in range(h_n):
        for b in range(nb):
            var lo = b * bs
            var hi = lo + bs
            if hi > s_n:
                hi = s_n
            for j in range(d_n):
                var acc: Float64 = 0.0
                for t in range(lo, hi):
                    acc += Float64(hk[(h * s_n + t) * d_n + j])
                rkbar[(h * 256 + b) * d_n + j] = acc / Float64(hi - lo)
        for b in range(nb):
            var sc: Float64 = 0.0
            for j in range(d_n):
                sc += Float64(hq[h * d_n + j]) * rkbar[(h * 256 + b) * d_n + j]
            rsc[h * 256 + b] = sc
        var keep_n = ns if ns < nb else nb
        for b in range(nb):
            var gt: Int = 0
            var eqlt: Int = 0
            for b2 in range(nb):
                if rsc[h * 256 + b2] > rsc[h * 256 + b]:
                    gt += 1
                elif rsc[h * 256 + b2] == rsc[h * 256 + b] and b2 < b:
                    eqlt += 1
            rsel[h * 256 + b] = 1 if gt + eqlt < keep_n else 0
        var mx: Float64 = -1e30
        for t in range(s_n):
            if rsel[h * 256 + (t // bs)] == 1:
                var dot: Float64 = 0.0
                for j in range(d_n):
                    dot += Float64(hq[h * d_n + j]) * Float64(hk[(h * s_n + t) * d_n + j])
                var sc = dot / Float64(d_n) ** 0.5
                if sc > mx:
                    mx = sc
        var z: Float64 = 0.0
        for t in range(s_n):
            if rsel[h * 256 + (t // bs)] == 1:
                var dot: Float64 = 0.0
                for j in range(d_n):
                    dot += Float64(hq[h * d_n + j]) * Float64(hk[(h * s_n + t) * d_n + j])
                z += exp(dot / Float64(d_n) ** 0.5 - mx)
        for d in range(d_n):
            var acc: Float64 = 0.0
            for t in range(s_n):
                if rsel[h * 256 + (t // bs)] == 1:
                    var dot: Float64 = 0.0
                    for j in range(d_n):
                        dot += Float64(hq[h * d_n + j]) * Float64(hk[(h * s_n + t) * d_n + j])
                    acc += exp(dot / Float64(d_n) ** 0.5 - mx) * \
                        Float64(hv[(h * s_n + t) * d_n + d])
            rref[h * d_n + d] = acc / z
    # device path
    var dq = ctx.enqueue_create_buffer[DType.float32](h_n * d_n)
    var dk = ctx.enqueue_create_buffer[DType.float32](h_n * s_n * d_n)
    var dv = ctx.enqueue_create_buffer[DType.float32](h_n * s_n * d_n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](h_n * d_n)
    var dkbar = ctx.enqueue_create_buffer[DType.float32](h_n * nb * d_n)
    var dsel = ctx.enqueue_create_buffer[DType.int32](h_n * nb)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.synchronize()
    ctx.enqueue_function[pool_kernel2](dk, dkbar, Int32(s_n), Int32(d_n),
        Int32(bs), Int32(nb), Int32(h_n),
        grid_dim=(h_n * nb * d_n + 255) // 256, block_dim=256)
    ctx.enqueue_function[select_kernel](dq, dkbar, dsel, Int32(nb),
        Int32(d_n), Int32(ns if ns < nb else nb), Int32(h_n),
        grid_dim=(h_n + 255) // 256, block_dim=256)
    ctx.enqueue_function[attn_kernel](dk, dv, dq, dsel, do_, Int32(s_n),
        Int32(d_n), Int32(bs), Int32(nb), Int32(h_n),
        grid_dim=(h_n * d_n + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(h_n * d_n):
        var got = Float64(ho[i])
        var want = rref[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case H=", h_n, " S=", s_n, " D=", d_n, " bs=", bs, " ns=",
        ns, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 4, 2](ctx, 0, 2, 1, 0):
        print("FAILED")
        return
    if not run_case[2, 1, 8](ctx, 0x1111111, 4, 1, 1):
        print("FAILED")
        return
    if not run_case[2, 8, 8](ctx, 0x2222222, 8, 1, 1):
        print("FAILED")
        return
    if not run_case[4, 12, 16](ctx, 0x3333333, 4, 8, 1):
        print("FAILED")
        return
    if not run_case[2, 10, 8](ctx, 0x4444444, 4, 2, 1):
        print("FAILED")
        return
    if not run_case[1, 8, 4](ctx, 0x5555555, 2, 2, 2):
        print("FAILED")
        return
    if not run_case[8, 256, 64](ctx, 0x6666666, 16, 4, 1):
        print("FAILED")
        return
    print("block-sparse-kv-selection mojo: all ok")
