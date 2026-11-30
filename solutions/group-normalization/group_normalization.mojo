# Group Normalization (LeetGPU #105) — Modular Mojo GPU kernel on the
# GB10. One THREAD per (batch, group): fp64 pass over the group's
# (C/G)*H*W contiguous elements accumulating sum and sum-of-squares
# (E[x^2] - mean^2 form), then a second pass normalizes and applies
# gamma/beta (per-channel). No atomics (one owner per group).
# Mojo 1.2.0, max.gpu.
from std.math import ceildiv, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def gn_kernel(x: Pointer[Float32, MutAnyOrigin],
              gm: Pointer[Float32, MutAnyOrigin],
              bt: Pointer[Float32, MutAnyOrigin],
              y: Pointer[Float32, MutAnyOrigin],
              C: Int32, HW: Int32, cg: Int32, G: Int32, eps: Float32):
    var n = Int(block_idx.x)
    var g = Int(block_idx.y) * Int(block_dim.x) + Int(thread_idx.x)
    if g < Int(G):
        var base = (n * Int(C) + g * Int(cg)) * Int(HW)
        var cnt = Int(cg) * Int(HW)
        var s: Float64 = 0.0
        var ss: Float64 = 0.0
        var i: Int = 0
        while i < cnt:
            var v = Float64(x.unsafe_offset(base + i)[])
            s += v
            ss += v * v
            i += 1
        var mean = s / Float64(cnt)
        var varr = ss / Float64(cnt) - mean * mean
        var inv = 1.0 / sqrt(varr + Float64(eps))
        i = 0
        while i < cnt:
            var c = i // Int(HW)
            var v = Float64(x.unsafe_offset(base + i)[])
            var gam = Float64(gm.unsafe_offset(g * Int(cg) + c)[])
            var bet = Float64(bt.unsafe_offset(g * Int(cg) + c)[])
            y.unsafe_offset(base + i)[] = Float32((v - mean) * inv * gam + bet)
            i += 1


def run_case[N: Int, C: Int, H: Int, W: Int, G: Int](ctx: DeviceContext,
        seed: UInt64, kind: Int, gs: Float64, gb: Float64, bs: Float64,
        bb: Float64) raises -> Bool:
    comptime HW = H * W
    comptime cg = C // G
    comptime n = N * C * HW
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hgm = ctx.enqueue_create_host_buffer[DType.float32](C)
    var hbt = ctx.enqueue_create_host_buffer[DType.float32](C)
    var hy = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        if kind == 1:
            hx[i] = 0.0
        elif kind == 2:
            hx[i] = Float32((rng_state >> 33) % 3000) / 1000.0
        else:
            hx[i] = Float32((rng_state >> 33) % 6000) / 1000.0 - 3.0
    for c in range(C):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hgm[c] = Float32(gs + Float64((rng_state >> 33) % 1000) / 1000.0 * (gb - gs))
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hbt[c] = Float32(bs + Float64((rng_state >> 33) % 1000) / 1000.0 * (bb - bs))
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](n)
    ctx.synchronize()
    for nn in range(N):
        for g in range(G):
            var base = (nn * C + g * cg) * HW
            var s: Float64 = 0.0
            var ss: Float64 = 0.0
            for i in range(cg * HW):
                var v = Float64(hx[base + i])
                s += v
                ss += v * v
            var mean = s / Float64(cg * HW)
            var varr = ss / Float64(cg * HW) - mean * mean
            var inv = 1.0 / sqrt(varr + 1e-5)
            for i in range(cg * HW):
                var c = i // HW
                href[base + i] = (Float64(hx[base + i]) - mean) * inv * Float64(
                    hgm[g * cg + c]) + Float64(hbt[g * cg + c])
    var dx = ctx.enqueue_create_buffer[DType.float32](n)
    var dgm = ctx.enqueue_create_buffer[DType.float32](C)
    var dbt = ctx.enqueue_create_buffer[DType.float32](C)
    var dy = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dgm, src_buf=hgm)
    ctx.enqueue_copy(dst_buf=dbt, src_buf=hbt)
    ctx.synchronize()
    comptime ng = ceildiv(G, 256)
    ctx.enqueue_function[gn_kernel](dx, dgm, dbt, dy, Int32(C), Int32(HW),
        Int32(cg), Int32(G), Float32(1e-5), grid_dim=(N, ng), block_dim=256)
    ctx.enqueue_copy(dst_buf=hy, src_buf=dy)
    ctx.synchronize()
    var bad = 0
    for i in range(n):
        var got = Float64(hy[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-4 + 1e-4 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case N=", N, " C=", C, " H=", H, " W=", W, " G=", G,
          " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 4, 2, 2, 2](ctx, 0x1111111, 0, 1.0, 1.0, 0.0, 0.0):
        print("FAILED")
        return
    if not run_case[2, 8, 4, 4, 1](ctx, 0x2222222, 0, 0.5, 1.5, -1.0, 1.0):
        print("FAILED")
        return
    if not run_case[2, 4, 3, 3, 4](ctx, 0x3333333, 0, 1.0, 1.0, 0.0, 0.0):
        print("FAILED")
        return
    if not run_case[2, 8, 4, 4, 2](ctx, 0x4444444, 1, 1.0, 1.0, 0.0, 0.0):
        print("FAILED")
        return
    if not run_case[3, 12, 7, 7, 4](ctx, 0x5555555, 0, 0.5, 2.0, -1.0, 1.0):
        print("FAILED")
        return
    if not run_case[2, 16, 8, 32, 4](ctx, 0x6666666, 0, 0.8, 1.2, -0.5, 0.5):
        print("FAILED")
        return
    print("group-normalization mojo: all ok")
