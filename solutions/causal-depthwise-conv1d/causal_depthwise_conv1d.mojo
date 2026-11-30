# Causal Depthwise Conv1d (LeetGPU #90) — Modular Mojo GPU kernel on
# the GB10. One THREAD per (l, d): fp64 K-tap dot over the causal
# window (src = l + k - (K-1), skipped when < 0) plus bias[d].
# Channels-last (B, L, D); harness kernel order (matches F.conv1d with
# left pad, unflipped weight). No atomics. Mojo 1.2.0, max.gpu.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def conv_kernel(x: Pointer[Float32, MutAnyOrigin],
                w: Pointer[Float32, MutAnyOrigin],
                b: Pointer[Float32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                L: Int32, D: Int32, K: Int32, Nb: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var LD = Int(L) * Int(D)
    var bi = t // LD
    var rem = t % LD
    var l = rem // Int(D)
    var d = rem % Int(D)
    if t < Int(Nb) * LD:
        var acc = Float64(b.unsafe_offset(d)[])
        var k: Int = 0
        while k < Int(K):
            var src = l + k - (Int(K) - 1)
            if src >= 0:
                acc += Float64(w.unsafe_offset(d * Int(K) + k)[]) * Float64(
                    x.unsafe_offset((bi * Int(L) + src) * Int(D) + d)[])
            k += 1
        o.unsafe_offset((bi * Int(L) + l) * Int(D) + d)[] = Float32(acc)


def run_case[B: Int, L: Int, D: Int, K: Int](ctx: DeviceContext,
        seed: UInt64) raises -> Bool:
    comptime n = B * L * D
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](D * K)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](D)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    for i in range(D * K):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hw[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    for i in range(D):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hb[i] = Float32((rng_state >> 33) % 1000) / 1000.0 - 0.5
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](n)
    ctx.synchronize()
    for bi in range(B):
        for l in range(L):
            for d in range(D):
                var acc: Float64 = Float64(hb[d])
                for k in range(K):
                    var src = l + k - (K - 1)
                    if src >= 0:
                        acc += Float64(hw[d * K + k]) * Float64(
                            hx[(bi * L + src) * D + d])
                href[(bi * L + l) * D + d] = acc
    var dx = ctx.enqueue_create_buffer[DType.float32](n)
    var dw = ctx.enqueue_create_buffer[DType.float32](D * K)
    var db = ctx.enqueue_create_buffer[DType.float32](D)
    var do_ = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.synchronize()
    comptime nthreads = B * L * D
    comptime ntb = ceildiv(nthreads, 256)
    ctx.enqueue_function[conv_kernel](dx, dw, db, do_, Int32(L), Int32(D),
        Int32(K), Int32(B), grid_dim=ntb, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(n):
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
    print("case B=", B, " L=", L, " D=", D, " K=", K, " ok (bad ", bad,
          ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 1, 1, 1](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[1, 2, 1, 2](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[2, 3, 4, 3](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[2, 32, 16, 4](ctx, 0x4444444):
        print("FAILED")
        return
    if not run_case[3, 30, 12, 3](ctx, 0x5555555):
        print("FAILED")
        return
    if not run_case[2, 256, 128, 4](ctx, 0x6666666):
        print("FAILED")
        return
    print("causal-depthwise-conv1d mojo: all ok")
