# Paged Chunked Prefill Attention (LeetGPU #145, hard) — Modular Mojo
# GPU kernel on the GB10. Mixed batch (decodes + prefill chunks) over
# a paged KV cache with GQA. Thread per (query token i, head h): seq s
# found by scanning cu_seqlens_q; position p = L - n + (i - lo); two
# fp64 passes over the causal prefix 0..p walking the paged cache via
# block_table[s, t // bs] (max, then z + V-accumulator); KV head
# g = h // (Hq/Hkv); cache row of (t, g) = ((blk*bs + slot)*Hkv + g).
# Padding table entries and garbage slots past L are never touched.
# fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from std.math import exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def paged_kernel(q: Pointer[Float32, MutAnyOrigin],
                 kc: Pointer[Float32, MutAnyOrigin],
                 vc: Pointer[Float32, MutAnyOrigin],
                 bt: Pointer[Int32, MutAnyOrigin],
                 cl: Pointer[Int32, MutAnyOrigin],
                 cu: Pointer[Int32, MutAnyOrigin],
                 o: Pointer[Float32, MutAnyOrigin],
                 NS: Int32, Hq: Int32, Hkv: Int32, D: Int32,
                 BS: Int32, MAXB: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var h = Int(block_idx.y)
    if i < Int(cu.unsafe_offset(Int(NS))[]):
        # seq s: last s with cu[s] <= i
        var s: Int = 0
        var ss: Int = 0
        while ss < Int(NS):
            if Int(cu.unsafe_offset(ss)[]) <= i:
                s = ss
            ss += 1
        var lo = Int(cu.unsafe_offset(s)[])
        var L = Int(cl.unsafe_offset(s)[])
        var n = Int(cu.unsafe_offset(s + 1)[]) - lo
        var p = L - n + (i - lo)
        var g = h // (Int(Hq) // Int(Hkv))
        var scale = 1.0 / sqrt(Float32(D))
        var qbase = (i * Int(Hq) + h) * Int(D)
        # pass 1: max over the causal prefix
        var mx: Float32 = -1e30
        var t: Int = 0
        while t <= p:
            var blk = Int(bt.unsafe_offset(s * Int(MAXB) + t // Int(BS))[])
            var row = (blk * Int(BS) + t % Int(BS)) * Int(Hkv) + g
            var acc: Float32 = 0.0
            var e: Int = 0
            while e < Int(D):
                acc += Float32(q.unsafe_offset(qbase + e)[]) * \
                    Float32(kc.unsafe_offset(row * Int(D) + e)[])
                e += 1
            var sc = acc * scale
            if sc > mx:
                mx = sc
            t += 1
        # pass 2: z + V-accumulator
        var z: Float32 = 0.0
        var e: Int = 0
        while e < Int(D):
            var acc2: Float32 = 0.0
            t = 0
            while t <= p:
                var blk = Int(bt.unsafe_offset(
                    s * Int(MAXB) + t // Int(BS))[])
                var row = (blk * Int(BS) + t % Int(BS)) * Int(Hkv) + g
                var acc: Float32 = 0.0
                var e2: Int = 0
                while e2 < Int(D):
                    acc += Float32(q.unsafe_offset(qbase + e2)[]) * \
                        Float32(kc.unsafe_offset(row * Int(D) + e2)[])
                    e2 += 1
                var w = exp(acc * scale - mx)
                z += w
                acc2 += w * Float32(vc.unsafe_offset(
                    row * Int(D) + e)[])
                t += 1
            o.unsafe_offset(qbase + e)[] = Float32(acc2 / z)
            e += 1


def run_case[NS: Int, TOTALQ: Int, HQ: Int, HKV: Int, D: Int, BS: Int](
        ctx: DeviceContext, seed: UInt64, kind: Int) raises -> Bool:
    # kind selects the (qlens, clens) batch (InlineArray unavailable in
    # Mojo 1.2 — shapes are fixed per kind, checked at runtime)
    comptime ns = NS
    comptime tq = TOTALQ
    comptime hq = HQ
    comptime hkv = HKV
    comptime d_n = D
    comptime bs = BS
    var qlens = ctx.enqueue_create_host_buffer[DType.int32](ns)
    var clens = ctx.enqueue_create_host_buffer[DType.int32](ns)
    ctx.synchronize()
    var okshape = True
    if ns == 1 and kind == 0:
        qlens[0] = 1
        clens[0] = 1
    elif ns == 1 and kind == 1:
        qlens[0] = 3
        clens[0] = 3
    elif ns == 4 and kind == 2:
        for s in range(4):
            qlens[s] = 1
        var cls = [1, 5, 17, 33]
        for s in range(4):
            clens[s] = Int32(cls[s])
    elif ns == 2 and kind == 3:
        qlens[0] = 4
        qlens[1] = 7
        clens[0] = 64
        clens[1] = 100
    elif ns == 6 and kind == 4:
        var qs = [1, 128, 1, 63, 256, 1]
        var cls = [2048, 128, 511, 777, 1300, 4096]
        for s in range(6):
            qlens[s] = Int32(qs[s])
            clens[s] = Int32(cls[s])
    else:
        okshape = False
    if not okshape:
        print("bad shape/kind combo")
        return False
    var needed = ctx.enqueue_create_host_buffer[DType.int32](ns)
    var maxb: Int = 0
    var sum_needed: Int = 0
    ctx.synchronize()
    for s in range(ns):
        var nb = (Int(clens[s]) + bs - 1) // bs
        needed[s] = Int32(nb)
        if nb > maxb:
            maxb = nb
        sum_needed += nb
    var pool = sum_needed + max(2, sum_needed // 2)
    # deterministic scatter: physical blocks in a shuffled order (LCG
    # permutation of 0..pool-1)
    var perm = ctx.enqueue_create_host_buffer[DType.int32](pool)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for x in range(pool):
        perm[x] = Int32(x)
    for x in range(pool - 1, 0, -1):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        var j = Int((rng_state >> 33) % UInt64(x + 1))
        var tmp = perm[x]
        perm[x] = perm[j]
        perm[j] = tmp
    var hbt = ctx.enqueue_create_host_buffer[DType.int32](ns * maxb)
    var hcl = ctx.enqueue_create_host_buffer[DType.int32](ns)
    var hcu = ctx.enqueue_create_host_buffer[DType.int32](ns + 1)
    var hqb = ctx.enqueue_create_host_buffer[DType.float32](
        tq * hq * d_n)
    var hkc = ctx.enqueue_create_host_buffer[DType.float32](
        pool * bs * hkv * d_n)
    var hvc = ctx.enqueue_create_host_buffer[DType.float32](
        pool * bs * hkv * d_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](tq * hq * d_n)
    ctx.synchronize()
    var nxt: Int = 0
    var cacc: Int = 0
    for s in range(ns):
        hcl[s] = Int32(clens[s])
        hcu[s] = Int32(cacc)
        cacc += Int(qlens[s])
        for j in range(Int(needed[s])):
            hbt[s * maxb + j] = perm[nxt + j]
        nxt += Int(needed[s])
        for j in range(Int(needed[s]), maxb):
            hbt[s * maxb + j] = perm[(nxt + j) % pool]
    hcu[ns] = Int32(cacc)
    for x in range(pool * bs * hkv * d_n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hkc[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hvc[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    for x in range(tq * hq * d_n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hqb[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](tq * hq * d_n)
    ctx.synchronize()
    var scale = 1.0 / sqrt(Float64(d_n))
    for i in range(tq):
        var s: Int = 0
        var ss: Int = 0
        while ss < ns:
            if Int(hcu[ss]) <= i:
                s = ss
            ss += 1
        var lo = Int(hcu[s])
        var L = Int(hcl[s])
        var n = Int(hcu[s + 1]) - lo
        var p = L - n + (i - lo)
        for h in range(hq):
            var g = h // (hq // hkv)
            var mx: Float64 = -1e30
            var t: Int = 0
            while t <= p:
                var blk = Int(hbt[s * maxb + t // bs])
                var row = (blk * bs + t % bs) * hkv + g
                var acc: Float64 = 0.0
                for e in range(d_n):
                    acc += Float64(hqb[(i * hq + h) * d_n + e]) * \
                        Float64(hkc[row * d_n + e])
                var sc = acc * scale
                if sc > mx:
                    mx = sc
                t += 1
            var z: Float64 = 0.0
            for e in range(d_n):
                var acc2: Float64 = 0.0
                t = 0
                while t <= p:
                    var blk = Int(hbt[s * maxb + t // bs])
                    var row = (blk * bs + t % bs) * hkv + g
                    var acc: Float64 = 0.0
                    for e2 in range(d_n):
                        acc += Float64(hqb[(i * hq + h) * d_n + e2]) * \
                            Float64(hkc[row * d_n + e2])
                    var w = exp(acc * scale - mx)
                    z += w
                    acc2 += w * Float64(hvc[row * d_n + e])
                    t += 1
                href[(i * hq + h) * d_n + e] = acc2 / z
    # device path
    var dq = ctx.enqueue_create_buffer[DType.float32](tq * hq * d_n)
    var dkc = ctx.enqueue_create_buffer[DType.float32](
        pool * bs * hkv * d_n)
    var dvc = ctx.enqueue_create_buffer[DType.float32](
        pool * bs * hkv * d_n)
    var dbt = ctx.enqueue_create_buffer[DType.int32](ns * maxb)
    var dcl = ctx.enqueue_create_buffer[DType.int32](ns)
    var dcu = ctx.enqueue_create_buffer[DType.int32](ns + 1)
    var do_ = ctx.enqueue_create_buffer[DType.float32](tq * hq * d_n)
    var hz = ctx.enqueue_create_host_buffer[DType.float32](tq * hq * d_n)
    ctx.synchronize()
    for x in range(tq * hq * d_n):
        hz[x] = 0.0
    ctx.enqueue_copy(dst_buf=dq, src_buf=hqb)
    ctx.enqueue_copy(dst_buf=dkc, src_buf=hkc)
    ctx.enqueue_copy(dst_buf=dvc, src_buf=hvc)
    ctx.enqueue_copy(dst_buf=dbt, src_buf=hbt)
    ctx.enqueue_copy(dst_buf=dcl, src_buf=hcl)
    ctx.enqueue_copy(dst_buf=dcu, src_buf=hcu)
    ctx.enqueue_copy(dst_buf=do_, src_buf=hz)
    ctx.synchronize()
    ctx.enqueue_function[paged_kernel](dq, dkc, dvc, dbt, dcl, dcu, do_,
        Int32(ns), Int32(hq), Int32(hkv), Int32(d_n), Int32(bs),
        Int32(maxb), grid_dim=((tq + 255) // 256, hq), block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for x in range(tq * hq * d_n):
        var got = Float64(ho[x])
        var want = href[x]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", x, "] got ", got, " want ", want)
    print("case ns=", ns, " tq=", tq, " Hq=", hq, " Hkv=", hkv, " d=",
        d_n, " bs=", bs, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    # min decode
    if not run_case[1, 1, 1, 1, 4, 1](ctx, 0x145145145, 0):
        print("FAILED")
        return
    # fresh prompt
    if not run_case[1, 3, 2, 2, 8, 4](ctx, 0x245245245, 1):
        print("FAILED")
        return
    # GQA decode, partial trailing blocks
    if not run_case[4, 4, 8, 2, 16, 4](ctx, 0x345345345, 2):
        print("FAILED")
        return
    # chunk after long prefix
    if not run_case[2, 11, 4, 2, 32, 16](ctx, 0x445445445, 3):
        print("FAILED")
        return
    # mixed batch
    if not run_case[6, 450, 16, 4, 128, 16](ctx, 0x545545545, 4):
        print("FAILED")
        return
    print("paged-chunked-prefill-attention mojo: all ok")
