# GRPO Surrogate Loss (LeetGPU #109) — Modular Mojo GPU kernels on the
# GB10. Kernel 1: one thread per prompt — fp64 population mean/std over
# the G rewards, A[b,g] = (R-mu)/(sigma+1e-8) written to scratch.
# Kernel 2: one thread per BLOCK of 4096 flattened tokens — fp64
# partial sum of min(r*A, clip(r)*A) - beta*(exp(d)-d-1) with A
# gathered via (idx // S). Kernel 3: thread 0 folds partials and
# writes output[0] = -total/(B*G*S). fp64 throughout. No atomics.
# Mojo 1.2.0, max.gpu.
from std.math import ceildiv, exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def adv_kernel(R: Pointer[Float32, MutAnyOrigin],
               A: Pointer[Float64, MutAnyOrigin],
               G: Int32):
    var b = Int(block_idx.x)
    var mu: Float64 = 0.0
    var g: Int = 0
    while g < Int(G):
        mu += Float64(R.unsafe_offset(b * Int(G) + g)[])
        g += 1
    mu = mu / Float64(G)
    var varr: Float64 = 0.0
    g = 0
    while g < Int(G):
        var d = Float64(R.unsafe_offset(b * Int(G) + g)[]) - mu
        varr += d * d
        g += 1
    var sigma = sqrt(varr / Float64(G))
    g = 0
    while g < Int(G):
        A.unsafe_offset(b * Int(G) + g)[] = (Float64(
            R.unsafe_offset(b * Int(G) + g)[]) - mu) / (sigma + 1e-8)
        g += 1


def partial_kernel(A: Pointer[Float64, MutAnyOrigin],
                   lp: Pointer[Float32, MutAnyOrigin],
                   lpo: Pointer[Float32, MutAnyOrigin],
                   lref: Pointer[Float32, MutAnyOrigin],
                   part: Pointer[Float64, MutAnyOrigin],
                   N: Int32, S: Int32, eps: Float64, beta: Float64):
    var pid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var BLK: Int = 4096
    var base = pid * BLK
    var s: Float64 = 0.0
    var i: Int = 0
    while i < BLK:
        var idx = base + i
        if idx < Int(N):
            var adv = A.unsafe_offset(idx // Int(S))[]
            var ratio = exp(Float64(lp.unsafe_offset(idx)[]) -
                            Float64(lpo.unsafe_offset(idx)[]))
            var rc = ratio
            if rc > 1.0 + eps:
                rc = 1.0 + eps
            if rc < 1.0 - eps:
                rc = 1.0 - eps
            var l1 = ratio * adv
            var l2 = rc * adv
            var L = l1
            if l2 < l1:
                L = l2
            var d = Float64(lref.unsafe_offset(idx)[]) - Float64(
                lp.unsafe_offset(idx)[])
            var K = exp(d) - d - 1.0
            s += L - beta * K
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


def run_case[B: Int, G: Int, S: Int](ctx: DeviceContext, seed: UInt64,
        mode: Int, eps: Float64, beta: Float64) raises -> Bool:
    # mode 0: statement example; 1: LCG random; 2: flat rewards (sigma 0)
    comptime n = B * G * S
    var hR = ctx.enqueue_create_host_buffer[DType.float32](B * G)
    var hlp = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hlpo = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hlref = ctx.enqueue_create_host_buffer[DType.float32](n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](1)
    ctx.synchronize()
    if mode == 0:
        hR[0] = 10.0
        hR[1] = 0.0
        hlp[0] = 0.1
        hlp[1] = 0.2
        hlp[2] = -0.5
        hlp[3] = -0.4
        for i in range(4):
            hlpo[i] = 0.0
            hlref[i] = 0.0
    elif mode == 2:
        for i in range(B * G):
            hR[i] = 5.0
        var rng_state: UInt64 = seed
        for i in range(n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hlp[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hlpo[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hlref[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    else:
        var rng_state: UInt64 = seed
        for i in range(B * G):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hR[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hlp[i] = Float32((rng_state >> 33) % 600) / 1000.0 - 0.3
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hlpo[i] = Float32((rng_state >> 33) % 600) / 1000.0 - 0.3
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hlref[i] = Float32((rng_state >> 33) % 600) / 1000.0 - 0.3
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](1)
    ctx.synchronize()
    var b: Int = 0
    var total: Float64 = 0.0
    while b < B:
        var mu: Float64 = 0.0
        for g in range(G):
            mu += Float64(hR[b * G + g])
        mu = mu / Float64(G)
        var varr: Float64 = 0.0
        for g in range(G):
            var dd = Float64(hR[b * G + g]) - mu
            varr += dd * dd
        var sigma = sqrt(varr / Float64(G))
        for g in range(G):
            var adv = (Float64(hR[b * G + g]) - mu) / (sigma + 1e-8)
            for s_i in range(S):
                var idx = (b * G + g) * S + s_i
                var ratio = exp(Float64(hlp[idx]) - Float64(hlpo[idx]))
                var rc = ratio
                if rc > 1.0 + eps:
                    rc = 1.0 + eps
                if rc < 1.0 - eps:
                    rc = 1.0 - eps
                var l1 = ratio * adv
                var l2 = rc * adv
                var L = l1
                if l2 < l1:
                    L = l2
                var d = Float64(hlref[idx]) - Float64(hlp[idx])
                var K = exp(d) - d - 1.0
                total += L - beta * K
        b += 1
    href[0] = -total / Float64(n)
    var dR = ctx.enqueue_create_buffer[DType.float32](B * G)
    var dlp = ctx.enqueue_create_buffer[DType.float32](n)
    var dlpo = ctx.enqueue_create_buffer[DType.float32](n)
    var dlref = ctx.enqueue_create_buffer[DType.float32](n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](1)
    var dA = ctx.enqueue_create_buffer[DType.float64](B * G)
    comptime np = ceildiv(n, 4096)
    var dp = ctx.enqueue_create_buffer[DType.float64](np)
    ctx.enqueue_copy(dst_buf=dR, src_buf=hR)
    ctx.enqueue_copy(dst_buf=dlp, src_buf=hlp)
    ctx.enqueue_copy(dst_buf=dlpo, src_buf=hlpo)
    ctx.enqueue_copy(dst_buf=dlref, src_buf=hlref)
    ctx.synchronize()
    ctx.enqueue_function[adv_kernel](dR, dA, Int32(G), grid_dim=B,
        block_dim=1)
    ctx.enqueue_function[partial_kernel](dA, dlp, dlpo, dlref, dp,
        Int32(n), Int32(S), eps, beta, grid_dim=np, block_dim=1)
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
    print("case B=", B, " G=", G, " S=", S, " eps=", eps, " beta=", beta,
          " got ", got, " want ", want, " ok" if ok else " BAD")
    return ok


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 2, 2](ctx, 0, 0, 0.2, 0.01):
        print("FAILED")
        return
    if not run_case[2, 4, 8](ctx, 0x1111111, 2, 0.2, 0.1):
        print("FAILED")
        return
    if not run_case[4, 2, 32](ctx, 0x2222222, 1, 0.1, 0.05):
        print("FAILED")
        return
    if not run_case[8, 8, 128](ctx, 0x3333333, 1, 0.2, 0.04):
        print("FAILED")
        return
    print("grpo-surrogate-loss mojo: all ok")
