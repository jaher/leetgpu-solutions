# INT8 KV-Cache Attention (LeetGPU #96, medium) — Modular Mojo GPU
# kernels on the GB10. Decode-phase MHA, single query per head:
#   scores[h,s] = (Q[h] · (K8[h,s,:]*k_scale[h,s])) / sqrt(D)
#   output[h,d] = Σ_s softmax(scores[h])[s] · (V8[h,s,d]*v_scale[h,s])
# Two kernels, block per head (the CUDA design without atomics):
#   1. scores_kernel: block per head, threads tile s; fp64 dequant
#      dot per s, per-head running max stored to mb[h].
#   2. final_kernel2: block per (head, d-chunk), thread per column;
#      each thread redundantly recomputes the fp64 score dot + z
#      (deterministic, no shared state, no atomics) then folds
#      w = exp(score - m) into its own column's acc; final divide.
#      Full-D score dot in BOTH chunks (the Triton lesson: scores
#      depend on all D columns; only the V-accumulator is chunk-local).
# fp32 I/O, fp64 accumulation (tol 1e-3). Mojo 1.2.0, max.gpu.
from std.math import exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def scores_kernel(q: Pointer[Float32, MutAnyOrigin],
                  k8: Pointer[Int8, MutAnyOrigin],
                  ks: Pointer[Float32, MutAnyOrigin],
                  sc: Pointer[Float32, MutAnyOrigin],
                  mb: Pointer[Float32, MutAnyOrigin],
                  S: Int32, D: Int32, ntile: Int32):
    # one BLOCK per head; thread tiles s; store score per s; each
    # thread writes its PRIVATE max to its own slot mb[h, tid] (no
    # cross-thread races); the consumer folds slot-wise.
    var h = Int(block_idx.x)
    var nt = Int(block_dim.x)
    var tid = Int(thread_idx.x)
    var mx: Float64 = -1e30
    var s = tid
    while s < Int(S):
        var acc: Float64 = 0.0
        var d: Int = 0
        while d < Int(D):
            acc += Float64(q.unsafe_offset(h * Int(D) + d)[]) * \
                Float64(k8.unsafe_offset(h * Int(S) * Int(D) + s * Int(D) + d)[]) * \
                Float64(ks.unsafe_offset(h * Int(S) + s)[])
            d += 1
        var v = Float32(acc / sqrt(Float64(D)))
        sc.unsafe_offset(h * Int(S) + s)[] = v
        var fv = Float64(v)
        if fv > mx:
            mx = fv
        s += nt
    mb.unsafe_offset(h * Int(ntile) + tid)[] = Float32(mx)


def final_kernel2(q: Pointer[Float32, MutAnyOrigin],
                  k8: Pointer[Int8, MutAnyOrigin],
                  ks: Pointer[Float32, MutAnyOrigin],
                  v8: Pointer[Int8, MutAnyOrigin],
                  vs: Pointer[Float32, MutAnyOrigin],
                  mb: Pointer[Float32, MutAnyOrigin],
                  o: Pointer[Float32, MutAnyOrigin],
                  S: Int32, D: Int32, ND: Int32):
    # block (h, dchunk), thread per column in the chunk (ND <= 32):
    # each thread re-dots the full D row for the score, folds w into
    # its own acc and a block-shared z via... no atomics — instead
    # thread 0 computes z for the whole head (one extra D-fold per s
    # is the same work) and stores it in mb[h, 1] first. Two-phase
    # within one launch is racy — so: z is computed HERE redundantly
    # per thread (identical value, deterministic), acc serially per
    # thread, final divide per thread. No shared state.
    var h = Int(block_idx.x)
    var c = Int(block_idx.y)
    var d = c * Int(ND) + Int(thread_idx.x)
    if d < Int(D):
        # fold the per-thread max slots into a true head max (NT
        # slots, deterministic fold, no races)
        var m: Float64 = -1e30
        var t: Int = 0
        while t < 256:
            var v = Float64(mb.unsafe_offset(h * 256 + t)[])
            if v > m:
                m = v
            t += 1
        var z: Float64 = 0.0
        var s: Int = 0
        while s < Int(S):
            var dot: Float64 = 0.0
            var dd: Int = 0
            while dd < Int(D):
                dot += Float64(q.unsafe_offset(h * Int(D) + dd)[]) * \
                    Float64(k8.unsafe_offset(h * Int(S) * Int(D) + s * Int(D) + dd)[]) * \
                    Float64(ks.unsafe_offset(h * Int(S) + s)[])
                dd += 1
            z += exp(dot / sqrt(Float64(D)) - m)
            s += 1
        var acc: Float64 = 0.0
        s = 0
        while s < Int(S):
            var dot: Float64 = 0.0
            var dd: Int = 0
            while dd < Int(D):
                dot += Float64(q.unsafe_offset(h * Int(D) + dd)[]) * \
                    Float64(k8.unsafe_offset(h * Int(S) * Int(D) + s * Int(D) + dd)[]) * \
                    Float64(ks.unsafe_offset(h * Int(S) + s)[])
                dd += 1
            var w = exp(dot / sqrt(Float64(D)) - m)
            acc += w * Float64(v8.unsafe_offset(h * Int(S) * Int(D) + s * Int(D) + d)[]) * \
                Float64(vs.unsafe_offset(h * Int(S) + s)[])
            s += 1
        o.unsafe_offset(h * Int(D) + d)[] = Float32(acc / z)


def run_case[H: Int, S: Int, D: Int](ctx: DeviceContext, seed: UInt64,
        kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random; 2: full-range int8
    comptime h = H
    comptime s = S
    comptime d = D
    var hq = ctx.enqueue_create_host_buffer[DType.float32](h * d)
    var hk8 = ctx.enqueue_create_host_buffer[DType.int8](h * s * d)
    var hv8 = ctx.enqueue_create_host_buffer[DType.int8](h * s * d)
    var hks = ctx.enqueue_create_host_buffer[DType.float32](h * s)
    var hvs = ctx.enqueue_create_host_buffer[DType.float32](h * s)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](h * d)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        hq[0] = 1.0
        hq[1] = 1.0
        hq[2] = 1.0
        hq[3] = 1.0
        for i in range(s):
            for j in range(d):
                hk8[i * d + j] = 10 if i == j else 0
                hv8[i * d + j] = Int8(10 * (i * 4 + j) + 10)
            hks[i] = 0.1
            hvs[i] = 0.1
    else:
        for i in range(h * d):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hq[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(h * s * d):
            if kind == 2:
                hk8[i] = 127 if (rng_state >> 40) % 2 == 0 else -128
                hv8[i] = -128 if (rng_state >> 41) % 2 == 0 else 127
            else:
                hk8[i] = Int8((rng_state >> 33) % 256) - 128
                hv8[i] = Int8((rng_state >> 35) % 256) - 128
        for i in range(h * s):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hks[i] = Float32((rng_state >> 33) % 500) / 1000.0 + 0.01
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hvs[i] = Float32((rng_state >> 33) % 500) / 1000.0 + 0.01
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](h * d)
    ctx.synchronize()
    for hh in range(h):
        var mx: Float64 = -1e30
        for ss in range(s):
            var acc: Float64 = 0.0
            for dd in range(d):
                acc += Float64(hq[hh * d + dd]) * Float64(hk8[hh * s * d + ss * d + dd]) * \
                    Float64(hks[hh * s + ss])
            var v = acc / sqrt(Float64(d))
            if v > mx:
                mx = v
        var z: Float64 = 0.0
        for ss in range(s):
            var acc: Float64 = 0.0
            for dd in range(d):
                acc += Float64(hq[hh * d + dd]) * Float64(hk8[hh * s * d + ss * d + dd]) * \
                    Float64(hks[hh * s + ss])
            z += exp(acc / sqrt(Float64(d)) - mx)
        for dd in range(d):
            var acc: Float64 = 0.0
            for ss in range(s):
                var acc2: Float64 = 0.0
                for dd2 in range(d):
                    acc2 += Float64(hq[hh * d + dd2]) * Float64(hk8[hh * s * d + ss * d + dd2]) * \
                        Float64(hks[hh * s + ss])
                acc += exp(acc2 / sqrt(Float64(d)) - mx) * \
                    Float64(hv8[hh * s * d + ss * d + dd]) * Float64(hvs[hh * s + ss])
            href[hh * d + dd] = acc / z
    # device path
    var dq = ctx.enqueue_create_buffer[DType.float32](h * d)
    var dk8 = ctx.enqueue_create_buffer[DType.int8](h * s * d)
    var dv8 = ctx.enqueue_create_buffer[DType.int8](h * s * d)
    var dks = ctx.enqueue_create_buffer[DType.float32](h * s)
    var dvs = ctx.enqueue_create_buffer[DType.float32](h * s)
    var do_ = ctx.enqueue_create_buffer[DType.float32](h * d)
    var dsc = ctx.enqueue_create_buffer[DType.float32](h * s)
    var dmb = ctx.enqueue_create_buffer[DType.float32](h * 256)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dk8, src_buf=hk8)
    ctx.enqueue_copy(dst_buf=dv8, src_buf=hv8)
    ctx.enqueue_copy(dst_buf=dks, src_buf=hks)
    ctx.enqueue_copy(dst_buf=dvs, src_buf=hvs)
    ctx.synchronize()
    ctx.enqueue_function[scores_kernel](dq, dk8, dks, dsc, dmb, Int32(s),
        Int32(d), Int32(256), grid_dim=h, block_dim=256)
    ctx.enqueue_function[final_kernel2](dq, dk8, dks, dv8, dvs, dmb, do_,
        Int32(s), Int32(d), Int32(32),
        grid_dim=(h, (d + 31) // 32), block_dim=32)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(h * d):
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
    print("case H=", h, " S=", s, " D=", d, " kind=", kind,
        " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 3, 4](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[1, 1, 8](ctx, 0x1111111, 1):
        print("FAILED")
        return
    if not run_case[2, 16, 16](ctx, 0x2222222, 2):
        print("FAILED")
        return
    if not run_case[4, 64, 32](ctx, 0x3333333, 1):
        print("FAILED")
        return
    if not run_case[2, 32, 256](ctx, 0x4444444, 1):
        print("FAILED")
        return
    print("int8-kv-cache-attention mojo: all ok")
