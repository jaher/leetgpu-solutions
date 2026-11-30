# DPO Sequence Loss (LeetGPU #108) — Modular Mojo GPU kernels on the
# GB10. Kernel 1: one thread per BLOCK of 4096 entries — fp64 partial
# sum of the stable softplus (z >= 0 -> log1p(exp(-z)); z < 0 -> -z +
# log1p(exp(z)), the branch that overflows a naive exp at |z| ~ 500).
# Kernel 2: thread 0 folds the partials and writes output[0] = total/B.
# fp64 throughout (matches the fp64 harness reference). No atomics.
# Mojo 1.2.0, max.gpu.
from std.math import ceildiv, exp, log1p
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def partial_kernel(clp: Pointer[Float32, MutAnyOrigin],
                   rlp: Pointer[Float32, MutAnyOrigin],
                   clr: Pointer[Float32, MutAnyOrigin],
                   rlr: Pointer[Float32, MutAnyOrigin],
                   part: Pointer[Float64, MutAnyOrigin],
                   B: Int32, beta: Float64):
    var pid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var BLK: Int = 4096
    var base = pid * BLK
    var s: Float64 = 0.0
    var i: Int = 0
    while i < BLK:
        var idx = base + i
        if idx < Int(B):
            var z = beta * ((Float64(clp.unsafe_offset(idx)[]) -
                             Float64(rlp.unsafe_offset(idx)[])) -
                            (Float64(clr.unsafe_offset(idx)[]) -
                             Float64(rlr.unsafe_offset(idx)[])))
            if z >= 0.0:
                s += log1p(exp(-z))
            else:
                s += -z + log1p(exp(z))
        i += 1
    part.unsafe_offset(pid)[] = s


def fold_kernel(part: Pointer[Float64, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                NP: Int32, B: Int32):
    var pid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if pid == 0:
        var total: Float64 = 0.0
        var j: Int = 0
        while j < Int(NP):
            total += part.unsafe_offset(j)[]
            j += 1
        o.unsafe_offset(0)[] = Float32(total / Float64(B))


def run_case[N: Int](ctx: DeviceContext, seed: UInt64, mode: Int,
        beta: Float64) raises -> Bool:
    # mode 0: statement example; 1: LCG random; 2: extreme +500/-500
    comptime n = N
    var hc = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hr = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hcr = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hrr = ctx.enqueue_create_host_buffer[DType.float32](n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](1)
    ctx.synchronize()
    if mode == 0:
        hc[0] = 0.0
        hc[1] = 1.0
        hc[2] = -1.0
        hc[3] = 2.0
        for i in range(4):
            hr[i] = 0.0
            hcr[i] = 0.0
            hrr[i] = 0.0
    elif mode == 2:
        for i in range(n):
            hc[i] = Float32(500 + i)
            hr[i] = 0.0
            hcr[i] = 0.0
            hrr[i] = 0.0
    elif mode == 3:
        # extreme negative z: softplus(-z) = -z ~ 500 (naive exp(z)
        # would overflow at z < -88; the stable branch handles it)
        for i in range(n):
            hc[i] = Float32(-500 - i)
            hr[i] = 0.0
            hcr[i] = 0.0
            hrr[i] = 0.0
    else:
        var rng_state: UInt64 = seed
        for i in range(n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hc[i] = Float32((rng_state >> 33) % 10000) / 1000.0 - 5.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hr[i] = Float32((rng_state >> 33) % 10000) / 1000.0 - 5.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hcr[i] = Float32((rng_state >> 33) % 10000) / 1000.0 - 5.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hrr[i] = Float32((rng_state >> 33) % 10000) / 1000.0 - 5.0
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](1)
    ctx.synchronize()
    var total: Float64 = 0.0
    for i in range(n):
        var z = beta * ((Float64(hc[i]) - Float64(hr[i])) -
                        (Float64(hcr[i]) - Float64(hrr[i])))
        if z >= 0.0:
            total += log1p(exp(-z))
        else:
            total += -z + log1p(exp(z))
    href[0] = total / Float64(n)
    var dc = ctx.enqueue_create_buffer[DType.float32](n)
    var dr = ctx.enqueue_create_buffer[DType.float32](n)
    var dcr = ctx.enqueue_create_buffer[DType.float32](n)
    var drr = ctx.enqueue_create_buffer[DType.float32](n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](1)
    comptime np = ceildiv(n, 4096)
    var dp = ctx.enqueue_create_buffer[DType.float64](np)
    ctx.enqueue_copy(dst_buf=dc, src_buf=hc)
    ctx.enqueue_copy(dst_buf=dr, src_buf=hr)
    ctx.enqueue_copy(dst_buf=dcr, src_buf=hcr)
    ctx.enqueue_copy(dst_buf=drr, src_buf=hrr)
    ctx.synchronize()
    ctx.enqueue_function[partial_kernel](dc, dr, dcr, drr, dp, Int32(n),
        beta, grid_dim=np, block_dim=1)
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
    var ok = diff <= 1e-6 + 1e-6 * awant
    print("case N=", n, " beta=", beta, " got ", got, " want ", want,
          " ok" if ok else " BAD")
    return ok


def main() raises:
    var ctx = DeviceContext()
    if not run_case[4](ctx, 0, 0, 0.1):
        print("FAILED")
        return
    if not run_case[1024](ctx, 0x1111111, 1, 0.1):
        print("FAILED")
        return
    if not run_case[65536](ctx, 0x2222222, 1, 0.1):
        print("FAILED")
        return
    if not run_case[8](ctx, 0, 2, 1.0):
        print("FAILED")
        return
    if not run_case[8](ctx, 0, 3, 1.0):
        print("FAILED")
        return
    print("dpo-sequence-loss mojo: all ok")
