# Decaying causal attention (LeetGPU #92, medium) — Modular Mojo GPU
# kernel on the GB10. output = (Q K^T/sqrt(D) ⊙ mask) V, mask[n,m] =
# gamma^(n-m) for m <= n else 0, NO softmax. One THREAD per query
# row: causal bound = row index; per output element accumulate
# sum_m score(m) * gamma^(n-m) * V[m] in fp64 (the #102 three-pass
# structure minus the normalization passes — a single weighted fold
# per (row, d)). gamma^age computed as exp(age * log(gamma)) in
# fp64 (pow-free).
# Mojo 1.2.0, max.gpu.
from std.math import exp, sqrt, log
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def decay_attn_kernel(q: Pointer[Float32, MutAnyOrigin],
                      k: Pointer[Float32, MutAnyOrigin],
                      v: Pointer[Float32, MutAnyOrigin],
                      o: Pointer[Float32, MutAnyOrigin],
                      N: Int32, D: Int32, gamma: Float32):
    var n = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if n < Int(N):
        var scale = 1.0 / sqrt(Float64(D))
        var lg = log(Float64(gamma))
        var e: Int = 0
        while e < Int(D):
            var acc: Float64 = 0.0
            var m: Int = 0
            while m <= n:
                var acc2: Float64 = 0.0
                var dd: Int = 0
                while dd < Int(D):
                    acc2 += Float64(q.unsafe_offset(n * Int(D) + dd)[]) * Float64(
                        k.unsafe_offset(m * Int(D) + dd)[])
                    dd += 1
                var age = Float64(n - m)
                acc += acc2 * scale * exp(age * lg) * Float64(
                    v.unsafe_offset(m * Int(D) + e)[])
                m += 1
            o.unsafe_offset(n * Int(D) + e)[] = Float32(acc)
            e += 1


def run_case[N: Int](ctx: DeviceContext, seed: UInt64, D: Int,
        gamma: Float64, kind: Int) raises -> Bool:
    # kind 0: randn; 1: zero Q/K; 2: all negative
    comptime n = N
    var hq = ctx.enqueue_create_host_buffer[DType.float32](n * D)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](n * D)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](n * D)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](n * D)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    var neg: Float32 = 1.0
    if kind == 2:
        neg = -1.0
    for i in range(n * D):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        var r = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        if kind == 1:
            hq[i] = 0.0
        else:
            hq[i] = neg * r
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        r = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        if kind == 1:
            hk[i] = 0.0
        else:
            hk[i] = neg * r
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        r = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        hv[i] = neg * r
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](n * D)
    ctx.synchronize()
    var scale = 1.0 / sqrt(Float64(D))
    var lg = log(gamma)
    for i in range(n):
        for e in range(D):
            var acc: Float64 = 0.0
            for m in range(i + 1):
                var acc2: Float64 = 0.0
                for dd in range(D):
                    acc2 += Float64(hq[i * D + dd]) * Float64(hk[m * D + dd])
                acc += acc2 * scale * exp(Float64(i - m) * lg) * Float64(
                    hv[m * D + e])
            href[i * D + e] = acc
    var dq = ctx.enqueue_create_buffer[DType.float32](n * D)
    var dk = ctx.enqueue_create_buffer[DType.float32](n * D)
    var dv = ctx.enqueue_create_buffer[DType.float32](n * D)
    var do_ = ctx.enqueue_create_buffer[DType.float32](n * D)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.synchronize()
    ctx.enqueue_function[decay_attn_kernel](dq, dk, dv, do_, Int32(n),
        Int32(D), Float32(gamma), grid_dim=(n + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(n * D):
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
    print("case N=", n, " D=", D, " g=", gamma, " kind=", kind,
        " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1](ctx, 0x1111111, 4, 0.9, 0):
        print("FAILED")
        return
    if not run_case[4](ctx, 0x2222222, 8, 1.0, 0):
        print("FAILED")
        return
    if not run_case[4](ctx, 0x3333333, 8, 0.1, 0):
        print("FAILED")
        return
    if not run_case[8](ctx, 0x4444444, 16, 0.9, 1):
        print("FAILED")
        return
    if not run_case[16](ctx, 0x5555555, 16, 0.8, 2):
        print("FAILED")
        return
    if not run_case[30](ctx, 0x6666666, 32, 0.95, 0):
        print("FAILED")
        return
    if not run_case[100](ctx, 0x7777777, 64, 0.9, 0):
        print("FAILED")
        return
    print("decaying-causal-attention mojo: all ok")
