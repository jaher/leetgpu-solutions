# Beam Search Step (LeetGPU #98) — Modular Mojo GPU kernel on the GB10.
# One THREAD per batch: K sequential rounds, each a plain scalar scan
# of the (K, V) candidate tile for the max not yet chosen (a taken-mask
# array local to the thread tracks winners). fp32 comparisons; scores
# distinct in test data. No atomics (thread-private state). K <= 32,
# V <= 100k: 32 * 400k = 12.8M scalar ops per thread worst case, but
# B threads run in parallel and the self-check shapes are small.
# The perf-size case is validated in the CUDA/spec2 paths.
# Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def beam_kernel(s: Pointer[Float32, MutAnyOrigin],
                l: Pointer[Float32, MutAnyOrigin],
                nb: Pointer[Float32, MutAnyOrigin],
                pb: Pointer[Int32, MutAnyOrigin],
                nt: Pointer[Int32, MutAnyOrigin],
                taken: Pointer[Int32, MutAnyOrigin],
                K: Int32, V: Int32):
    var b = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var BK = Int(K)
    var BV = Int(V)
    # taken flag base for this batch: (b * K * V)
    var tbase = b * BK * BV
    for out_i in range(BK):
        var best: Float32 = -3.0e38
        var best_idx: Int = -1
        for k in range(BK):
            var bs = s.unsafe_offset(b * BK + k)[]
            for v in range(BV):
                var flat = k * BV + v
                if taken.unsafe_offset(tbase + flat)[] == 0:
                    var c = bs + l.unsafe_offset((b * BK + k) * BV + v)[]
                    if c > best:
                        best = c
                        best_idx = flat
        nb.unsafe_offset(b * BK + out_i)[] = best
        pb.unsafe_offset(b * BK + out_i)[] = Int32(best_idx // BV)
        nt.unsafe_offset(b * BK + out_i)[] = Int32(best_idx % BV)
        taken.unsafe_offset(tbase + best_idx)[] = 1


def run_case[B: Int, K: Int, V: Int](ctx: DeviceContext,
        seed: UInt64) raises -> Bool:
    comptime ns = B * K
    comptime nl = B * K * V
    var hs = ctx.enqueue_create_host_buffer[DType.float32](ns)
    var hl = ctx.enqueue_create_host_buffer[DType.float32](nl)
    var hnb = ctx.enqueue_create_host_buffer[DType.float32](ns)
    var hpb = ctx.enqueue_create_host_buffer[DType.int32](ns)
    var hnt = ctx.enqueue_create_host_buffer[DType.int32](ns)
    var htk = ctx.enqueue_create_host_buffer[DType.int32](nl)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(ns):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hs[i] = Float32((rng_state >> 33) % 10000) / 1000.0 - 5.0
    for i in range(nl):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hl[i] = -Float32((rng_state >> 33) % 10000) / 1000.0
    for i in range(nl):
        htk[i] = 0
    # host reference: sort all candidates descending
    var hrefs = ctx.enqueue_create_host_buffer[DType.float32](ns)
    var hrefp = ctx.enqueue_create_host_buffer[DType.int32](ns)
    var hrefq = ctx.enqueue_create_host_buffer[DType.int32](ns)
    ctx.synchronize()
    for b in range(B):
        # collect and selection-sort top K (K small)
        var best_s = ctx.enqueue_create_host_buffer[DType.float32](K)
        var best_i = ctx.enqueue_create_host_buffer[DType.int32](K)
        ctx.synchronize()
        for j in range(K):
            best_s[j] = -3.0e38
            best_i[j] = -1
        for k in range(K):
            for v in range(V):
                var c = hs[b * K + k] + hl[(b * K + k) * V + v]
                # insertion into the top-K list: scan from the tail for
                # the first slot whose incumbent < c (descending list).
                # Slot search MUST compare the incumbent at slot itself —
                # a `while slot > 0 and best_s[slot-1] < c` scan degenerates
                # at K=1 (slot==0 unconditionally overwrites: last-wins).
                var slot: Int = 0
                while slot < K and best_s[slot] >= c:
                    slot += 1
                if slot < K:
                    var m: Int = K - 1
                    while m > slot:
                        best_s[m] = best_s[m - 1]
                        best_i[m] = best_i[m - 1]
                        m -= 1
                    best_s[slot] = c
                    best_i[slot] = Int32(k * V + v)
        for j in range(K):
            hrefs[b * K + j] = best_s[j]
            hrefp[b * K + j] = Int32(Int(best_i[j]) // V)
            hrefq[b * K + j] = Int32(Int(best_i[j]) % V)
    var ds = ctx.enqueue_create_buffer[DType.float32](ns)
    var dl = ctx.enqueue_create_buffer[DType.float32](nl)
    var dnb = ctx.enqueue_create_buffer[DType.float32](ns)
    var dpb = ctx.enqueue_create_buffer[DType.int32](ns)
    var dnt = ctx.enqueue_create_buffer[DType.int32](ns)
    var dtk = ctx.enqueue_create_buffer[DType.int32](nl)
    ctx.enqueue_copy(dst_buf=ds, src_buf=hs)
    ctx.enqueue_copy(dst_buf=dl, src_buf=hl)
    ctx.enqueue_copy(dst_buf=dtk, src_buf=htk)
    ctx.synchronize()
    ctx.enqueue_function[beam_kernel](ds, dl, dnb, dpb, dnt, dtk, Int32(K),
        Int32(V), grid_dim=B, block_dim=1)
    ctx.enqueue_copy(dst_buf=hnb, src_buf=dnb)
    ctx.enqueue_copy(dst_buf=hpb, src_buf=dpb)
    ctx.enqueue_copy(dst_buf=hnt, src_buf=dnt)
    ctx.synchronize()
    var bad = 0
    for j in range(ns):
        if Int(hpb[j]) != Int(hrefp[j]) or Int(hnt[j]) != Int(hrefq[j]):
            bad += 1
            if bad <= 3:
                print("  idx [", j, "] got ", hpb[j], hnt[j],
                      " want ", hrefp[j], hrefq[j])
        var diff = Float64(hnb[j]) - Float64(hrefs[j])
        if diff < 0:
            diff = -diff
        if diff > 1e-4:
            bad += 1
            if bad <= 3:
                print("  score [", j, "] got ", hnb[j], " want ", hrefs[j])
    print("case B=", B, " K=", K, " V=", V, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 1, 8](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[3, 2, 2](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[2, 4, 8](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[4, 8, 128](ctx, 0x4444444):
        print("FAILED")
        return
    if not run_case[8, 4, 255](ctx, 0x5555555):
        print("FAILED")
        return
    print("beam-search-step mojo: all ok")
