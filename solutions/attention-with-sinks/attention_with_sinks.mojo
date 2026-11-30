# Attention with Sinks (LeetGPU #112, medium) — Modular Mojo GPU
# kernels on the GB10. StreamingLLM attention: query i attends key j
# iff (j <= i) AND (j < num_sinks OR j >= i - window_size + 1).
# One THREAD per (query row, output column): the column owns its own
# fp64 accumulator; scores are recomputed per column (all columns need
# the same score — the #96 redundancy pattern, no shared state, no
# atomics, no scratch allocation in device code). Two passes over the
# allowed key range (sinks [0, min(ns, i+1)) then window
# [max(ns, i-ws+1), i]): pass 1 folds the running max m; pass 2 folds
# z = Σ exp(score - m) and the column accumulator; final divide.
# fp32 I/O, fp64 accumulation.
# Mojo 1.2.0, max.gpu.
from std.math import exp
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def sinks_kernel2(q: Pointer[Float32, MutAnyOrigin],
                  k: Pointer[Float32, MutAnyOrigin],
                  v: Pointer[Float32, MutAnyOrigin],
                  o: Pointer[Float32, MutAnyOrigin],
                  M: Int32, N: Int32, ns: Int32, ws: Int32,
                  inv_scale: Float32):
    # one thread per (query row, output column): the column owns its
    # own fp64 accumulator, recomputes the score dot per key (all
    # columns need the same score — recomputed per column, matching
    # the int8-kv #96 redundancy pattern), two-pass max/z.
    var flat = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(N)
    if flat < Int(M) * n:
        var i = flat // n
        var t3 = flat % n
        var scale = inv_scale
        var hi1 = Int(ns)
        if hi1 > i + 1:
            hi1 = i + 1
        var lo2 = i - Int(ws) + 1
        if lo2 < Int(ns):
            lo2 = Int(ns)
        if lo2 < 0:
            lo2 = 0
        # pass 1: max
        var mx: Float32 = -1e30
        var j: Int = 0
        while j < hi1:
            var acc: Float32 = 0.0
            var t: Int = 0
            while t < n:
                acc += q.unsafe_offset(i * n + t)[] * k.unsafe_offset(j * n + t)[]
                t += 1
            var sc = acc * scale
            if sc > mx:
                mx = sc
            j += 1
        j = lo2
        while j <= i:
            var acc: Float32 = 0.0
            var t: Int = 0
            while t < n:
                acc += q.unsafe_offset(i * n + t)[] * k.unsafe_offset(j * n + t)[]
                t += 1
            var sc = acc * scale
            if sc > mx:
                mx = sc
            j += 1
        # pass 2: z and this column's accumulator
        var z: Float32 = 0.0
        var accc: Float32 = 0.0
        j = 0
        while j < hi1:
            var acc: Float32 = 0.0
            var t: Int = 0
            while t < n:
                acc += q.unsafe_offset(i * n + t)[] * k.unsafe_offset(j * n + t)[]
                t += 1
            var w = exp(acc * scale - mx)
            z += w
            accc += w * v.unsafe_offset(j * n + t3)[]
            j += 1
        j = lo2
        while j <= i:
            var acc: Float32 = 0.0
            var t: Int = 0
            while t < n:
                acc += q.unsafe_offset(i * n + t)[] * k.unsafe_offset(j * n + t)[]
                t += 1
            var w = exp(acc * scale - mx)
            z += w
            accc += w * v.unsafe_offset(j * n + t3)[]
            j += 1
        o.unsafe_offset(i * n + t3)[] = Float32(accc / z)


def run_case[M: Int, N: Int](ctx: DeviceContext, seed: UInt64,
        ns: Int, ws: Int, kind: Int, reps: Int = 1) raises -> Bool:
    # kind 0: statement example; 1: uniform random [-1,1]
    comptime m = M
    comptime n = N
    var hq = ctx.enqueue_create_host_buffer[DType.float32](m * n)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](m * n)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](m * n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](m * n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        for i in range(m):
            for j in range(n):
                hq[i * n + j] = 1.0 if i == j else 0.0
                hk[i * n + j] = 1.0 if i == j else 0.0
                hv[i * n + j] = Float32(i * 4 + j + 1)
    else:
        for i in range(m * n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hq[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hk[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hv[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](m * n)
    ctx.synchronize()
    var scale = 1.0 / Float64(n) ** 0.5
    for i in range(m):
        var hi1 = ns
        if hi1 > i + 1:
            hi1 = i + 1
        var lo2 = i - ws + 1
        if lo2 < ns:
            lo2 = ns
        if lo2 < 0:
            lo2 = 0
        var scores = ctx.enqueue_create_host_buffer[DType.float64](m)
        ctx.synchronize()
        var mx: Float64 = -1e30
        for j in range(hi1):
            var acc: Float64 = 0.0
            for t in range(n):
                acc += Float64(hq[i * n + t]) * Float64(hk[j * n + t])
            var v = acc * scale
            scores[j] = v
            if v > mx:
                mx = v
        for j in range(lo2, i + 1):
            var acc: Float64 = 0.0
            for t in range(n):
                acc += Float64(hq[i * n + t]) * Float64(hk[j * n + t])
            var v = acc * scale
            scores[j] = v
            if v > mx:
                mx = v
        var z: Float64 = 0.0
        for j in range(hi1):
            z += exp(scores[j] - mx)
        for j in range(lo2, i + 1):
            z += exp(scores[j] - mx)
        for t in range(n):
            var acc: Float64 = 0.0
            for j in range(hi1):
                acc += exp(scores[j] - mx) * Float64(hv[j * n + t])
            for j in range(lo2, i + 1):
                acc += exp(scores[j] - mx) * Float64(hv[j * n + t])
            href[i * n + t] = acc / z
    # device path
    var dq = ctx.enqueue_create_buffer[DType.float32](m * n)
    var dk = ctx.enqueue_create_buffer[DType.float32](m * n)
    var dv = ctx.enqueue_create_buffer[DType.float32](m * n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](m * n)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.synchronize()
    ctx.enqueue_function[sinks_kernel2](dq, dk, dv, do_, Int32(m),
        Int32(n), Int32(ns), Int32(ws), Float32(scale),
        grid_dim=(m * n + 255) // 256, block_dim=256)
    if reps > 1:
        for r in range(reps):
            ctx.enqueue_function[sinks_kernel2](dq, dk, dv, do_, Int32(m),
                Int32(n), Int32(ns), Int32(ws), Float32(scale),
                grid_dim=(m * n + 255) // 256, block_dim=256)
        ctx.synchronize()
        print("reps ", reps)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(m * n):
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
    print("case M=", m, " N=", n, " ns=", ns, " ws=", ws, " kind=",
        kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[4, 4](ctx, 0, 1, 2, 0):
        print("FAILED")
        return
    if not run_case[1, 8](ctx, 0x1111111, 1, 1, 1):
        print("FAILED")
        return
    if not run_case[16, 16](ctx, 0x2222222, 16, 3, 1):
        print("FAILED")
        return
    if not run_case[16, 16](ctx, 0x3333333, 4, 1, 1):
        print("FAILED")
        return
    if not run_case[64, 128](ctx, 0x4444444, 4, 16, 1):
        print("FAILED")
        return
    if not run_case[128, 64](ctx, 0x5555555, 4, 32, 1):
        print("FAILED")
        return
    # perf-shape slot with 50 reps (M=512, d=128, ns=8, ws=256): the rep
    # diff between binaries gives the per-launch kernel time
    if not run_case[512, 128](ctx, 0x6666666, 8, 256, 1, 50):
        print("FAILED")
        return
    print("attention-with-sinks mojo: all ok")
