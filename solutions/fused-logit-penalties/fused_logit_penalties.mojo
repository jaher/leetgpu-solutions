# Fused Logit Penalties (LeetGPU #121) — Modular Mojo GPU kernels on
# the GB10. NO atomics on this driver path, and generated-token counts
# race under duplicate writes — so counts are computed WITHOUT them:
# kernel 1 marks seen[b, v] (duplicate stores write the same 1 —
# benign). Kernel 2: one thread per (b, v) counts occurrences of v in
# the request's generated list by a plain O(G) scan (G <= 512, V
# threads in parallel; the prompt list is only needed for `seen`).
# Kernel 3: one thread per (b, v) applies the three penalties in the
# required order. Self-checks vs a host reference. Mojo 1.2.0,
# max.gpu.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def mark_kernel(prompt: Pointer[Int32, MutAnyOrigin],
                gen: Pointer[Int32, MutAnyOrigin],
                seen: Pointer[Int32, MutAnyOrigin],
                P: Int32, G: Int32, V: Int32, slots: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var PG = Int(P) + Int(G)
    if t < Int(slots):
        var b = t // PG
        var s = t % PG
        var tok: Int32
        if s < Int(P):
            tok = prompt.unsafe_offset(b * Int(P) + s)[]
        else:
            tok = gen.unsafe_offset(b * Int(G) + (s - Int(P)))[]
        if tok >= 0:
            seen.unsafe_offset(b * Int(V) + Int(tok))[] = 1


def count_kernel(gen: Pointer[Int32, MutAnyOrigin],
                 cnt: Pointer[Int32, MutAnyOrigin],
                 G: Int32, V: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var b = t // Int(V)
    var v = t % Int(V)
    var c: Int32 = 0
    var g0 = b * Int(G)
    var j: Int = 0
    while j < Int(G):
        if gen.unsafe_offset(g0 + j)[] == Int32(v):
            c += 1
        j += 1
    cnt.unsafe_offset(t)[] = c


def penalty_kernel(logits: Pointer[Float32, MutAnyOrigin],
                   seen: Pointer[Int32, MutAnyOrigin],
                   cnt: Pointer[Int32, MutAnyOrigin],
                   pres: Pointer[Float32, MutAnyOrigin],
                   freq: Pointer[Float32, MutAnyOrigin],
                   rep: Pointer[Float32, MutAnyOrigin],
                   outb: Pointer[Float32, MutAnyOrigin],
                   V: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var b = t // Int(V)
    var sv = seen.unsafe_offset(t)[]
    var cv = cnt.unsafe_offset(t)[]
    var z = Float64(logits.unsafe_offset(t)[])
    if sv != 0:
        if z > 0.0:
            z = z / Float64(rep.unsafe_offset(b)[])
        else:
            z = z * Float64(rep.unsafe_offset(b)[])
    if cv > 0:
        z -= Float64(freq.unsafe_offset(b)[]) * Float64(cv)
        z -= Float64(pres.unsafe_offset(b)[])
    outb.unsafe_offset(t)[] = Float32(z)


def run_case[B: Int, V: Int, P: Int, G: Int](ctx: DeviceContext,
        seed: UInt64, mode: Int) raises -> Bool:
    # mode 0: statement example; 1: LCG random; 2: all padding
    comptime nl = B * V
    var hl = ctx.enqueue_create_host_buffer[DType.float32](nl)
    var hp = ctx.enqueue_create_host_buffer[DType.int32](B * P)
    var hg = ctx.enqueue_create_host_buffer[DType.int32](B * G)
    var hpres = ctx.enqueue_create_host_buffer[DType.float32](B)
    var hfreq = ctx.enqueue_create_host_buffer[DType.float32](B)
    var hrep = ctx.enqueue_create_host_buffer[DType.float32](B)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](nl)
    ctx.synchronize()
    if mode == 0:
        hl[0] = 1.0
        hl[1] = -2.0
        hl[2] = 3.0
        hl[3] = 0.5
        hl[4] = 0.0
        hl[5] = -1.0
        hl[6] = 2.0
        hl[7] = 1.0
        hl[8] = -1.0
        hl[9] = 0.0
        hl[10] = 4.0
        hl[11] = -3.0
        hp[0] = 1
        hp[1] = 3
        hp[2] = -1
        hp[3] = 0
        hp[4] = 0
        hp[5] = 2
        hg[0] = 2
        hg[1] = 2
        hg[2] = 5
        hg[3] = -1
        hg[4] = 4
        hg[5] = -1
        hg[6] = -1
        hg[7] = -1
        hpres[0] = 0.5
        hpres[1] = 1.0
        hfreq[0] = 0.25
        hfreq[1] = 0.5
        hrep[0] = 2.0
        hrep[1] = 1.0
    elif mode == 2:
        var rng_state: UInt64 = seed
        for i in range(nl):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hl[i] = Float32((rng_state >> 33) % 100000) / 1000.0 - 50.0
        for i in range(B * P):
            hp[i] = -1
        for i in range(B * G):
            hg[i] = -1
        for b in range(B):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hpres[b] = Float32((rng_state >> 33) % 2000) / 1000.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hfreq[b] = Float32((rng_state >> 33) % 2000) / 1000.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hrep[b] = Float32((rng_state >> 33) % 1500) / 1000.0 + 0.5
    else:
        var rng_state: UInt64 = seed
        for i in range(nl):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hl[i] = Float32((rng_state >> 33) % 100000) / 1000.0 - 50.0
        for i in range(B * P):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hp[i] = Int32((rng_state >> 33) % UInt64(V + 1)) - 1
        for i in range(B * G):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hg[i] = Int32((rng_state >> 33) % UInt64(V + 1)) - 1
        for b in range(B):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hpres[b] = Float32((rng_state >> 33) % 2000) / 1000.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hfreq[b] = Float32((rng_state >> 33) % 2000) / 1000.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hrep[b] = Float32((rng_state >> 33) % 1500) / 1000.0 + 0.5
    # host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](nl)
    ctx.synchronize()
    for b in range(B):
        var cnt = ctx.enqueue_create_host_buffer[DType.int32](V)
        var seen = ctx.enqueue_create_host_buffer[DType.int32](V)
        ctx.synchronize()
        for v in range(V):
            cnt[v] = 0
            seen[v] = 0
        for t in range(P):
            var tok = Int(hp[b * P + t])
            if tok >= 0:
                seen[tok] = 1
        for t in range(G):
            var tok = Int(hg[b * G + t])
            if tok >= 0:
                cnt[tok] += 1
                seen[tok] = 1
        for v in range(V):
            var z = Float64(hl[b * V + v])
            if seen[v] != 0:
                if z > 0.0:
                    z = z / Float64(hrep[b])
                else:
                    z = z * Float64(hrep[b])
            if cnt[v] > 0:
                z -= Float64(hfreq[b]) * Float64(cnt[v])
                z -= Float64(hpres[b])
            href[b * V + v] = z
    # device path
    var dl = ctx.enqueue_create_buffer[DType.float32](nl)
    var dp = ctx.enqueue_create_buffer[DType.int32](B * P)
    var dg = ctx.enqueue_create_buffer[DType.int32](B * G)
    var dpres = ctx.enqueue_create_buffer[DType.float32](B)
    var dfreq = ctx.enqueue_create_buffer[DType.float32](B)
    var drep = ctx.enqueue_create_buffer[DType.float32](B)
    var do_ = ctx.enqueue_create_buffer[DType.float32](nl)
    var dseen = ctx.enqueue_create_buffer[DType.int32](nl)
    var dcnt = ctx.enqueue_create_buffer[DType.int32](nl)
    ctx.enqueue_copy(dst_buf=dl, src_buf=hl)
    ctx.enqueue_copy(dst_buf=dp, src_buf=hp)
    ctx.enqueue_copy(dst_buf=dg, src_buf=hg)
    ctx.enqueue_copy(dst_buf=dpres, src_buf=hpres)
    ctx.enqueue_copy(dst_buf=dfreq, src_buf=hfreq)
    ctx.enqueue_copy(dst_buf=drep, src_buf=hrep)
    # seen flags must start zeroed (mark only writes 1s; the device
    # buffer is uninitialized memory)
    var hzero = ctx.enqueue_create_host_buffer[DType.int32](nl)
    ctx.synchronize()
    for i in range(nl):
        hzero[i] = 0
    ctx.enqueue_copy(dst_buf=dseen, src_buf=hzero)
    ctx.synchronize()
    comptime slot_n = B * (P + G)
    ctx.enqueue_function[mark_kernel](dp, dg, dseen, Int32(P), Int32(G),
        Int32(V), Int32(slot_n), grid_dim=ceildiv(slot_n, 256),
        block_dim=256)
    ctx.enqueue_function[count_kernel](dg, dcnt, Int32(G), Int32(V),
        grid_dim=ceildiv(nl, 256), block_dim=256)
    ctx.enqueue_function[penalty_kernel](dl, dseen, dcnt, dpres, dfreq,
        drep, do_, Int32(V), grid_dim=ceildiv(nl, 256), block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(nl):
        var got = Float64(ho[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-5 + 1e-5 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case B=", B, " V=", V, " P=", P, " G=", G, " mode=", mode,
          " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 6, 3, 4](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[2, 8, 2, 2](ctx, 0x1111111, 1):
        print("FAILED")
        return
    if not run_case[3, 33, 6, 5](ctx, 0x2222222, 1):
        print("FAILED")
        return
    if not run_case[2, 8, 2, 2](ctx, 0x3333333, 2):
        print("FAILED")
        return
    print("fused-logit-penalties mojo: all ok")
