# Split-KV Attention Reduction (LeetGPU #128, medium) — Modular Mojo
# GPU kernels on the GB10. Flash-decoding split merge:
#   m[h] = max_s lse[s, h]; w[s] = exp(lse - m);
#   output[h, d] = Σ_s w·pout[s, h, d] / Σ_s w
# Two kernels (fp64): max_kernel (thread per head, S-fold — per-thread
# private max over its stripe written to DISJOINT slots then folded by
# the consumer), merge_kernel (thread per (h, d): m folded from the
# slots, w/z/acc folded over S).
# fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from std.math import exp
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def max_kernel(lse: Pointer[Float32, MutAnyOrigin],
               mb: Pointer[Float64, MutAnyOrigin],
               S: Int32, H: Int32, NS: Int32):
    # thread per (h, s-chunk of NS): private max over its stripe to a
    # disjoint slot mb[h, chunk]
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(H) * Int(NS):
        var h = t // Int(NS)
        var c = t % Int(NS)
        var mx: Float64 = -1e30
        var s: Int = c
        while s < Int(S):
            var lv = Float64(lse.unsafe_offset(s * Int(H) + h)[])
            if lv > mx:
                mx = lv
            s += Int(NS)
        mb.unsafe_offset(t)[] = mx


def merge_kernel(po: Pointer[Float32, MutAnyOrigin],
                 lse: Pointer[Float32, MutAnyOrigin],
                 mb: Pointer[Float64, MutAnyOrigin],
                 o: Pointer[Float32, MutAnyOrigin],
                 S: Int32, H: Int32, D: Int32, NS: Int32):
    # thread per (h, d): fold the NS max slots, then w/z/acc over S
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(H) * Int(D):
        var h = t // Int(D)
        var d = t % Int(D)
        var m: Float64 = -1e30
        var c: Int = 0
        while c < Int(NS):
            var v = mb.unsafe_offset(h * Int(NS) + c)[]
            if v > m:
                m = v
            c += 1
        var z: Float64 = 0.0
        var acc: Float64 = 0.0
        var s: Int = 0
        while s < Int(S):
            var lv = Float64(lse.unsafe_offset(s * Int(H) + h)[])
            var w = exp(lv - m)
            z += w
            acc += w * Float64(po.unsafe_offset(
                s * Int(H) * Int(D) + h * Int(D) + d)[])
            s += 1
        o.unsafe_offset(t)[] = Float32(acc / z)


def run_case[S: Int, H: Int, D: Int](ctx: DeviceContext, kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random; 2: one -inf split;
    # 3: extreme spread
    comptime s_n = S
    comptime h_n = H
    comptime d_n = D
    var hpo = ctx.enqueue_create_host_buffer[DType.float32](s_n * h_n * d_n)
    var hlse = ctx.enqueue_create_host_buffer[DType.float32](s_n * h_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](h_n * d_n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x128128128
    if kind == 0:
        hpo[0] = 1.0
        hpo[1] = 2.0
        hpo[2] = 4.0
        hpo[3] = 0.0
        hpo[4] = 3.0
        hpo[5] = 4.0
        hpo[6] = 0.0
        hpo[7] = 8.0
        hlse[0] = 0.0
        hlse[1] = 1.0986122886681098
        hlse[2] = 0.0
        hlse[3] = 0.0
    else:
        for i in range(s_n * h_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hpo[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(s_n * h_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var v = Float64((rng_state >> 33) % 2000) / 1000.0 - 1.0
            if kind == 3:
                v *= 100.0
            hlse[i] = Float32(v)
        if kind == 2:
            for h in range(h_n):
                hlse[2 * h_n + h] = -3.402823466e38  # -inf stand-in
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](h_n * d_n)
    ctx.synchronize()
    for h in range(h_n):
        var m: Float64 = -1e30
        for s in range(s_n):
            var lv = Float64(hlse[s * h_n + h])
            if lv > m:
                m = lv
        var z: Float64 = 0.0
        for s in range(s_n):
            z += exp(Float64(hlse[s * h_n + h]) - m)
        for d in range(d_n):
            var acc: Float64 = 0.0
            for s in range(s_n):
                acc += exp(Float64(hlse[s * h_n + h]) - m) * \
                    Float64(hpo[s * h_n * d_n + h * d_n + d])
            href[h * d_n + d] = acc / z
    # device path
    var dpo = ctx.enqueue_create_buffer[DType.float32](s_n * h_n * d_n)
    var dlse = ctx.enqueue_create_buffer[DType.float32](s_n * h_n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](h_n * d_n)
    var dmb = ctx.enqueue_create_buffer[DType.float64](h_n * 4)
    ctx.enqueue_copy(dst_buf=dpo, src_buf=hpo)
    ctx.enqueue_copy(dst_buf=dlse, src_buf=hlse)
    ctx.synchronize()
    ctx.enqueue_function[max_kernel](dlse, dmb, Int32(s_n), Int32(h_n),
        Int32(4), grid_dim=(h_n * 4 + 255) // 256, block_dim=256)
    ctx.enqueue_function[merge_kernel](dpo, dlse, dmb, do_, Int32(s_n),
        Int32(h_n), Int32(d_n), Int32(4), grid_dim=(h_n * d_n + 255) // 256,
        block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(h_n * d_n):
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
    print("case S=", s_n, " H=", h_n, " D=", d_n, " kind=", kind,
        " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 2, 2](ctx, 0):
        print("FAILED")
        return
    if not run_case[1, 4, 8](ctx, 1):
        print("FAILED")
        return
    if not run_case[8, 4, 16](ctx, 1):
        print("FAILED")
        return
    if not run_case[8, 4, 16](ctx, 3):
        print("FAILED")
        return
    if not run_case[16, 8, 32](ctx, 1):
        print("FAILED")
        return
    print("split-kv-attention-reduction mojo: all ok")
