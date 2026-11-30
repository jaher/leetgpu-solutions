# Min-P Sampling (LeetGPU #104) — Modular Mojo GPU kernel on the GB10.
# One THREAD per row: pass 1 scalar max over V; pass 2 exp(z-m), zero
# e < min_p, fp64 denominator; pass 3 recompute exp and store e/denom.
# The reference masks in the e domain (e < min_p -> 0) with fp32
# accumulation; fp64 here is tighter. Rows independent — no atomics.
# Mojo 1.2.0, max.gpu.
from std.math import exp
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def minp_kernel(z: Pointer[Float32, MutAnyOrigin],
                p: Pointer[Float32, MutAnyOrigin],
                V: Int32, minp: Float32):
    var b = Int(block_idx.x)
    var base = b * Int(V)
    # pass 1: row max
    var m: Float64 = -1e30
    var v: Int = 0
    while v < Int(V):
        var zv = Float64(z.unsafe_offset(base + v)[])
        if zv > m:
            m = zv
        v += 1
    # pass 2: exp + mask + denominator
    var denom: Float64 = 0.0
    v = 0
    while v < Int(V):
        var e = exp(Float64(z.unsafe_offset(base + v)[]) - m)
        if e < Float64(minp):
            e = 0.0
        denom += e
        v += 1
    # pass 3: store normalized
    v = 0
    while v < Int(V):
        var e = exp(Float64(z.unsafe_offset(base + v)[]) - m)
        if e < Float64(minp):
            e = 0.0
        p.unsafe_offset(base + v)[] = Float32(e / denom)
        v += 1


def run_case[B: Int, V: Int](ctx: DeviceContext, mode: Int,
        minp: Float64) raises -> Bool:
    # modes 0-4: the CUDA spec's handmade rows; 5: LCG random
    comptime n = B * V
    var hz = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hp = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    if mode == 0:
        hz[0] = 1.0
        hz[1] = 2.0
        hz[2] = 3.0
    elif mode == 1:
        hz[0] = 3.0
        hz[1] = 3.0
        hz[2] = 1.0
        hz[3] = -2.0
    elif mode == 2:
        hz[0] = -1.0
        hz[1] = 0.0
        hz[2] = 1.0
        hz[3] = 2.0
        hz[4] = 3.0
        hz[5] = 0.5
        hz[6] = 0.5
        hz[7] = 0.5
        hz[8] = 0.5
        hz[9] = 0.5
    elif mode == 3:
        # B=3, V=6: near-1 case (all-int lists build int64 in torch —
        # keep these explicit Float32 stores)
        hz[0] = 0.0
        hz[1] = 1.0
        hz[2] = 5.0
        hz[3] = 2.0
        hz[4] = 3.0
        hz[5] = -1.0
        hz[6] = 10.0
        hz[7] = -10.0
        hz[8] = 0.0
        hz[9] = 0.0
        hz[10] = 0.0
        hz[11] = 0.0
        hz[12] = 1.0
        hz[13] = 2.0
        hz[14] = 3.0
        hz[15] = 4.0
        hz[16] = 5.0
        hz[17] = 6.0
    elif mode == 4:
        for i in range(16):
            hz[i] = 0.0
    else:
        var rng_state: UInt64 = 0x5555555
        for i in range(n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hz[i] = Float32((rng_state >> 33) % 100000) / 1000.0 - 50.0
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](n)
    ctx.synchronize()
    for b in range(B):
        var base = b * V
        var m: Float64 = -1e30
        for v in range(V):
            var zv = Float64(hz[base + v])
            if zv > m:
                m = zv
        var denom: Float64 = 0.0
        var es = ctx.enqueue_create_host_buffer[DType.float64](V)
        ctx.synchronize()
        for v in range(V):
            var e = exp(Float64(hz[base + v]) - m)
            if e < minp:
                e = 0.0
            es[v] = e
            denom += e
        for v in range(V):
            href[base + v] = es[v] / denom
    var dz = ctx.enqueue_create_buffer[DType.float32](n)
    var dp = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=dz, src_buf=hz)
    ctx.synchronize()
    ctx.enqueue_function[minp_kernel](dz, dp, Int32(V), Float32(minp),
        grid_dim=B, block_dim=1)
    ctx.enqueue_copy(dst_buf=hp, src_buf=dp)
    ctx.synchronize()
    var bad = 0
    for i in range(n):
        var got = Float64(hp[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-6 + 1e-6 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case B=", B, " V=", V, " mp=", minp, " mode=", mode,
          " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 3](ctx, 0, 0.05):
        print("FAILED")
        return
    if not run_case[1, 4](ctx, 1, 0.5):
        print("FAILED")
        return
    if not run_case[2, 5](ctx, 2, 0.0):
        print("FAILED")
        return
    if not run_case[3, 6](ctx, 3, 0.99):
        print("FAILED")
        return
    if not run_case[2, 8](ctx, 4, 0.1):
        print("FAILED")
        return
    if not run_case[8, 512](ctx, 5, 0.05):
        print("FAILED")
        return
    print("min-p-sampling mojo: all ok")
