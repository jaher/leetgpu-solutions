# Speculative Decoding Verification (LeetGPU #87) — Modular Mojo GPU
# kernel on the GB10. One THREAD per sequence: the accept/reject chain
# is inherently serial; each position's V-wide work (adjusted total,
# inverse-CDF scan, bonus CDF) is a plain scalar fp32 loop over V
# (fp32 accumulation order EXACTLY matches the reference's float acc —
# integer output means exact token match, so summation order matters).
# Threads run in parallel across sequences. No atomics. Mojo 1.2.0,
# max.gpu.
from std.math import ceil
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def verify_kernel(dt: Pointer[Int32, MutAnyOrigin],
                  dp: Pointer[Float32, MutAnyOrigin],
                  tp: Pointer[Float32, MutAnyOrigin],
                  us: Pointer[Float32, MutAnyOrigin],
                  outb: Pointer[Int32, MutAnyOrigin],
                  T: Int32, V: Int32):
    var b = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var B = Int(block_dim.y)  # unused; bounds via out size not needed
    # walk
    var alive = True
    var i: Int = 0
    while alive and i < Int(T):
        var tok = Int(dt.unsafe_offset(b * Int(T) + i)[])
        var p = dp.unsafe_offset((b * Int(T) + i) * Int(V) + tok)[]
        var q = tp.unsafe_offset((b * Int(T) + i) * Int(V) + tok)[]
        var alpha = q / p
        if alpha > 1.0:
            alpha = 1.0
        var u = us.unsafe_offset(b * (Int(T) + 1) + i)[]
        if u < alpha:
            outb.unsafe_offset(b * (Int(T) + 1) + i)[] = Int32(tok)
        else:
            alive = False
            var r = us.unsafe_offset(b * (Int(T) + 1) + Int(T))[]
            # adjusted total (fp32)
            var total: Float32 = 0.0
            var v: Int = 0
            while v < Int(V):
                var d = tp.unsafe_offset((b * Int(T) + i) * Int(V) + v)[] - dp.unsafe_offset((b * Int(T) + i) * Int(V) + v)[]
                if d > 0.0:
                    total += d
                v += 1
            if total > 0.0:
                var acc: Float32 = 0.0
                var res: Int = Int(V) - 1
                var found = False
                v = 0
                while v < Int(V) and not found:
                    var d2 = tp.unsafe_offset((b * Int(T) + i) * Int(V) + v)[] - dp.unsafe_offset((b * Int(T) + i) * Int(V) + v)[]
                    if d2 < 0.0:
                        d2 = 0.0
                    acc += d2
                    if acc / total >= r:
                        res = v
                        found = True
                    v += 1
                outb.unsafe_offset(b * (Int(T) + 1) + i)[] = Int32(res)
            else:
                # uniform: ceil(r*V - 1) clamped
                var fv = ceil(r * Float32(V) - 1.0)
                if fv < 0.0:
                    fv = 0.0
                if fv > Float32(V) - 1.0:
                    fv = Float32(V) - 1.0
                outb.unsafe_offset(b * (Int(T) + 1) + i)[] = Int32(fv)
        i += 1
    if alive:
        # bonus from cumsum(target[b, T-1])
        var r = us.unsafe_offset(b * (Int(T) + 1) + Int(T))[]
        var acc: Float32 = 0.0
        var res: Int = Int(V) - 1
        var found = False
        var v: Int = 0
        while v < Int(V) and not found:
            acc += tp.unsafe_offset((b * Int(T) + (Int(T) - 1)) * Int(V) + v)[]
            if acc >= r:
                res = v
                found = True
            v += 1
        outb.unsafe_offset(b * (Int(T) + 1) + Int(T))[] = Int32(res)


def run_case[B: Int, T: Int, V: Int](ctx: DeviceContext, seed: UInt64,
        kind: Int) raises -> Bool:
    comptime ndp = B * T * V
    var hdt = ctx.enqueue_create_host_buffer[DType.int32](B * T)
    var hdp = ctx.enqueue_create_host_buffer[DType.float32](ndp)
    var htp = ctx.enqueue_create_host_buffer[DType.float32](ndp)
    var hus = ctx.enqueue_create_host_buffer[DType.float32](B * (T + 1))
    var hout = ctx.enqueue_create_host_buffer[DType.int32](B * (T + 1))
    ctx.synchronize()
    var rng_state: UInt64 = seed
    # sparse probs: K active tokens per (b, i)
    comptime K = 64 if V >= 64 else V
    for b in range(B):
        for i in range(T):
            # pick K distinct tokens via a stride walk (deterministic)
            var wsum: Float32 = 0.0
            var k: Int = 0
            while k < K:
                rng_state = rng_state * 6364136223846793005 + 1442695040888963407
                var tok = Int((rng_state >> 33) % UInt64(V))
                # avoid dup within this position (rare; nudge)
                var dup = False
                var kk: Int = 0
                while kk < k:
                    # recompute would be expensive; just accept possible
                    # dup risk by nudging
                    tok = (tok + 1) % V
                    kk += 1
                var w = Float32((rng_state >> 33) % 1000) / 1000.0 + 0.001
                if hdp[((b * T) + i) * V + tok] > 0.0:
                    w = 0.0  # skip duplicates silently
                else:
                    hdp[((b * T) + i) * V + tok] = w
                    wsum += w
                k += 1
            if wsum > 0.0:
                for v in range(V):
                    hdp[((b * T) + i) * V + v] = hdp[((b * T) + i) * V + v] / wsum
            # target: different sparse set
            var wsum2: Float32 = 0.0
            k = 0
            while k < K:
                rng_state = rng_state * 6364136223846793005 + 1442695040888963407
                var tok = Int((rng_state >> 33) % UInt64(V))
                if htp[((b * T) + i) * V + tok] == 0.0:
                    var w = Float32((rng_state >> 33) % 1000) / 1000.0 + 0.001
                    htp[((b * T) + i) * V + tok] = w
                    wsum2 += w
                k += 1
            if wsum2 > 0.0:
                for v in range(V):
                    htp[((b * T) + i) * V + v] = htp[((b * T) + i) * V + v] / wsum2
    # draft tokens from dp support
    for b in range(B):
        for i in range(T):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var r = Float32((rng_state >> 33) % 1000) / 1000.0
            var acc: Float32 = 0.0
            var chosen: Int = V - 1
            var v: Int = 0
            while v < V:
                acc += hdp[((b * T) + i) * V + v]
                if acc >= r:
                    chosen = v
                    break
                v += 1
            hdt[b * T + i] = Int32(chosen)
    for j in range(B * (T + 1)):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hus[j] = Float32((rng_state >> 33) % 1000) / 1000.0
    if kind == 1:
        # accept-all: tp == dp
        for j in range(ndp):
            htp[j] = hdp[j]
    # host reference
    var href = ctx.enqueue_create_host_buffer[DType.int32](B * (T + 1))
    ctx.synchronize()
    for j in range(B * (T + 1)):
        href[j] = 0
    for b in range(B):
        var alive = True
        var i: Int = 0
        while alive and i < T:
            var tok = Int(hdt[b * T + i])
            var p = hdp[((b * T) + i) * V + tok]
            var q = htp[((b * T) + i) * V + tok]
            var alpha = q / p
            if alpha > 1.0:
                alpha = 1.0
            var u = hus[b * (T + 1) + i]
            if u < alpha:
                href[b * (T + 1) + i] = Int32(tok)
            else:
                alive = False
                var r = hus[b * (T + 1) + T]
                var total: Float32 = 0.0
                for v in range(V):
                    var d = htp[((b * T) + i) * V + v] - hdp[((b * T) + i) * V + v]
                    if d > 0.0:
                        total += d
                if total > 0.0:
                    var acc: Float32 = 0.0
                    var res: Int = V - 1
                    for v in range(V):
                        var d2 = htp[((b * T) + i) * V + v] - hdp[((b * T) + i) * V + v]
                        if d2 < 0.0:
                            d2 = 0.0
                        acc += d2
                        if acc / total >= r:
                            res = v
                            break
                    href[b * (T + 1) + i] = Int32(res)
                else:
                    var fv = ceil(r * Float32(V) - 1.0)
                    if fv < 0.0:
                        fv = 0.0
                    if fv > Float32(V) - 1.0:
                        fv = Float32(V) - 1.0
                    href[b * (T + 1) + i] = Int32(fv)
            i += 1
        if alive:
            var r = hus[b * (T + 1) + T]
            var acc: Float32 = 0.0
            var res: Int = V - 1
            for v in range(V):
                acc += htp[((b * T) + (T - 1)) * V + v]
                if acc >= r:
                    res = v
                    break
            href[b * (T + 1) + T] = Int32(res)
    var ddt = ctx.enqueue_create_buffer[DType.int32](B * T)
    var ddp = ctx.enqueue_create_buffer[DType.float32](ndp)
    var dtp = ctx.enqueue_create_buffer[DType.float32](ndp)
    var dus = ctx.enqueue_create_buffer[DType.float32](B * (T + 1))
    var dout = ctx.enqueue_create_buffer[DType.int32](B * (T + 1))
    # output prefilled 0 (spec contract; unreached positions stay 0)
    for j in range(B * (T + 1)):
        hout[j] = 0
    ctx.enqueue_copy(dst_buf=ddt, src_buf=hdt)
    ctx.enqueue_copy(dst_buf=ddp, src_buf=hdp)
    ctx.enqueue_copy(dst_buf=dtp, src_buf=htp)
    ctx.enqueue_copy(dst_buf=dus, src_buf=hus)
    ctx.enqueue_copy(dst_buf=dout, src_buf=hout)
    ctx.synchronize()
    ctx.enqueue_function[verify_kernel](ddt, ddp, dtp, dus, dout, Int32(T),
        Int32(V), grid_dim=B, block_dim=1)
    ctx.enqueue_copy(dst_buf=hout, src_buf=dout)
    ctx.synchronize()
    var bad = 0
    for j in range(B * (T + 1)):
        if Int(hout[j]) != Int(href[j]):
            bad += 1
            if bad <= 3:
                print("  [", j, "] got ", hout[j], " want ", href[j])
    print("case B=", B, " T=", T, " V=", V, " kind=", kind,
          " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 1, 4](ctx, 0x1111111, 0):
        print("FAILED")
        return
    if not run_case[4, 4, 16](ctx, 0x2222222, 1):
        print("FAILED")
        return
    if not run_case[4, 8, 64](ctx, 0x3333333, 0):
        print("FAILED")
        return
    if not run_case[8, 8, 256](ctx, 0x4444444, 0):
        print("FAILED")
        return
    if not run_case[4, 6, 30](ctx, 0x5555555, 0):
        print("FAILED")
        return
    print("speculative-decoding-verification mojo: all ok")
