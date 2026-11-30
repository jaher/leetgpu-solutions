# PPO Clipped Surrogate Loss (LeetGPU #107) — Modular Mojo GPU kernels
# on the GB10. Kernel 1: one thread per BLOCK of 4096 flattened tokens
# — fp64 partial sum of min(r*A, clip(r,1-e,1+e)*A) over the block.
# Kernel 2: one thread folds the (few) partials in fp64 and writes
# output[0] = -total/(B*S). fp64 throughout the reduction (matches the
# fp64 harness reference). exp of fp32 diffs widened to fp64. No
# atomics (one owner per partial). Mojo 1.2.0, max.gpu.
from std.math import ceildiv, exp
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def partial_kernel(a: Pointer[Float32, MutAnyOrigin],
                   lp: Pointer[Float32, MutAnyOrigin],
                   lpo: Pointer[Float32, MutAnyOrigin],
                   part: Pointer[Float64, MutAnyOrigin],
                   N: Int32, eps: Float32):
    var pid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var BLK: Int = 4096
    var base = pid * BLK
    var s: Float64 = 0.0
    var i: Int = 0
    while i < BLK:
        var idx = base + i
        if idx < Int(N):
            var adv = Float64(a.unsafe_offset(idx)[])
            var ratio = exp(Float64(lp.unsafe_offset(idx)[]) -
                            Float64(lpo.unsafe_offset(idx)[]))
            var rc = ratio
            if rc > Float64(1.0) + Float64(eps):
                rc = Float64(1.0) + Float64(eps)
            if rc < Float64(1.0) - Float64(eps):
                rc = Float64(1.0) - Float64(eps)
            var l1 = ratio * adv
            var l2 = rc * adv
            if l2 < l1:
                s += l2
            else:
                s += l1
        i += 1
    part.unsafe_offset(pid)[] = s


def fold_kernel(part: Pointer[Float64, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                NP: Int32, N: Int32):
    var pid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if pid == 0:
        var total: Float64 = 0.0
        var j: Int = 0
        while j < Int(NP):
            total += part.unsafe_offset(j)[]
            j += 1
        o.unsafe_offset(0)[] = Float32(-total / Float64(N))


def run_case[N: Int](ctx: DeviceContext, seed: UInt64, mode: Int,
        eps: Float64, BS: Int) raises -> Bool:
    # mode 0: statement example values; 1: LCG random normal-ish
    comptime n = N
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hlp = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hlpo = ctx.enqueue_create_host_buffer[DType.float32](n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](1)
    ctx.synchronize()
    if mode == 0:
        ha[0] = 1.0
        ha[1] = -2.0
        ha[2] = 3.0
        ha[3] = -4.0
        hlp[0] = 0.26236426446749066   # log(1.3)
        hlp[1] = -0.35667494393873245  # log(0.7)
        hlp[2] = 0.09531017980432493   # log(1.1)
        hlp[3] = -0.22314355131420976  # log(0.8)
        for i in range(4):
            hlpo[i] = 0.0
    else:
        var rng_state: UInt64 = seed
        for i in range(n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            # box-muller-ish: sum of 3 uniforms - 1.5 approximates normal
            var u: Float64 = 0.0
            var k: Int = 0
            while k < 3:
                u += Float64((rng_state >> 33) % 1000000) / 1000000.0
                rng_state = rng_state * 6364136223846793005 + 1442695040888963407
                k += 1
            ha[i] = Float32((u - 1.5) * 3.4641)   # ~N(0,3)
            u = 0.0
            k = 0
            while k < 3:
                u += Float64((rng_state >> 33) % 1000000) / 1000000.0
                rng_state = rng_state * 6364136223846793005 + 1442695040888963407
                k += 1
            hlp[i] = Float32((u - 1.5) * 1.1547)  # ~N(0,1)
            u = 0.0
            k = 0
            while k < 3:
                u += Float64((rng_state >> 33) % 1000000) / 1000000.0
                rng_state = rng_state * 6364136223846793005 + 1442695040888963407
                k += 1
            hlpo[i] = Float32((u - 1.5) * 1.1547)
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](1)
    ctx.synchronize()
    var total: Float64 = 0.0
    for i in range(n):
        var adv = Float64(ha[i])
        var ratio = exp(Float64(hlp[i]) - Float64(hlpo[i]))
        var rc = ratio
        if rc > 1.0 + eps:
            rc = 1.0 + eps
        if rc < 1.0 - eps:
            rc = 1.0 - eps
        var l1 = ratio * adv
        var l2 = rc * adv
        if l2 < l1:
            total += l2
        else:
            total += l1
    href[0] = -total / Float64(n)
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    var dlp = ctx.enqueue_create_buffer[DType.float32](n)
    var dlpo = ctx.enqueue_create_buffer[DType.float32](n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](1)
    comptime np = ceildiv(n, 4096)
    var dp = ctx.enqueue_create_buffer[DType.float64](np)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=dlp, src_buf=hlp)
    ctx.enqueue_copy(dst_buf=dlpo, src_buf=hlpo)
    ctx.synchronize()
    ctx.enqueue_function[partial_kernel](da, dlp, dlpo, dp, Int32(n),
        Float32(eps), grid_dim=np, block_dim=1)
    ctx.enqueue_function[fold_kernel](dp, do_, Int32(np), Int32(n),
        grid_dim=1, block_dim=1)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var got = Float64(ho[0])
    var want = href[0]
    var diff = got - want
    if diff < 0:
        diff = -diff
    var awant = want if want > 0 else -want
    var ok = diff <= 1e-5 + 1e-5 * awant
    print("case N=", n, " eps=", eps, " got ", got, " want ", want,
          " ok" if ok else " BAD")
    return ok


def main() raises:
    var ctx = DeviceContext()
    if not run_case[4](ctx, 0, 0, 0.2, 4):
        print("FAILED")
        return
    if not run_case[1024](ctx, 0x1111111, 1, 0.2, 1024):
        print("FAILED")
        return
    if not run_case[8192](ctx, 0x2222222, 1, 0.1, 8192):
        print("FAILED")
        return
    if not run_case[65536](ctx, 0x3333333, 1, 0.2, 65536):
        print("FAILED")
        return
    print("ppo-clipped-surrogate-loss mojo: all ok")
