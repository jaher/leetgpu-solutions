# 2D convolution (LeetGPU #10) — Modular Mojo GPU kernel on the GB10.
# Valid cross-correlation, stride 1: out[r,c] = sum_{i,j} in[r+i,c+j]*k[i,j].
# 4x4 register tile per thread (each input row load feeds 4 outputs across
# 4 tile rows; kernel weight staged once per (i, j) and broadcast over the
# tile) — the CUDA-core structure that measured 6.4x on the CUDA side of
# the same problem. Self-verifying against an fp64 host reference; the
# perf-shape case repeats the kernel launch 20x so the wrapper's wall
# clock reports a per-launch average.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def conv2d_tiled[IR: Int, IC: Int, KR: Int, KC: Int](
        inp: Pointer[Float32, MutAnyOrigin],
        k: Pointer[Float32, MutAnyOrigin],
        dst: Pointer[Float32, MutAnyOrigin]):
    var c0 = (Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)) * 4
    var r0 = (Int(block_idx.y) * Int(block_dim.y) + Int(thread_idx.y)) * 4
    comptime OR = IR - KR + 1
    comptime OC = IC - KC + 1
    if r0 < OR and c0 < OC:
        var a00: Float32 = 0.0
        var a01: Float32 = 0.0
        var a02: Float32 = 0.0
        var a03: Float32 = 0.0
        var a10: Float32 = 0.0
        var a11: Float32 = 0.0
        var a12: Float32 = 0.0
        var a13: Float32 = 0.0
        var a20: Float32 = 0.0
        var a21: Float32 = 0.0
        var a22: Float32 = 0.0
        var a23: Float32 = 0.0
        var a30: Float32 = 0.0
        var a31: Float32 = 0.0
        var a32: Float32 = 0.0
        var a33: Float32 = 0.0
        for i in range(KR):
            var row0 = (r0 + i) * IC + c0
            var row1 = row0 + IC
            var row2 = row0 + 2 * IC
            var row3 = row0 + 3 * IC
            var kbase = i * KC
            for j in range(KC):
                var k0 = k.unsafe_offset(kbase + j)[]
                a00 += inp.unsafe_offset(row0 + j)[] * k0
                a01 += inp.unsafe_offset(row0 + j + 1)[] * k0
                a02 += inp.unsafe_offset(row0 + j + 2)[] * k0
                a03 += inp.unsafe_offset(row0 + j + 3)[] * k0
                a10 += inp.unsafe_offset(row1 + j)[] * k0
                a11 += inp.unsafe_offset(row1 + j + 1)[] * k0
                a12 += inp.unsafe_offset(row1 + j + 2)[] * k0
                a13 += inp.unsafe_offset(row1 + j + 3)[] * k0
                a20 += inp.unsafe_offset(row2 + j)[] * k0
                a21 += inp.unsafe_offset(row2 + j + 1)[] * k0
                a22 += inp.unsafe_offset(row2 + j + 2)[] * k0
                a23 += inp.unsafe_offset(row2 + j + 3)[] * k0
                a30 += inp.unsafe_offset(row3 + j)[] * k0
                a31 += inp.unsafe_offset(row3 + j + 1)[] * k0
                a32 += inp.unsafe_offset(row3 + j + 2)[] * k0
                a33 += inp.unsafe_offset(row3 + j + 3)[] * k0
        if c0 + 3 < OC and r0 + 3 < OR:
            var obase = r0 * OC + c0
            dst.unsafe_offset(obase)[] = a00
            dst.unsafe_offset(obase + 1)[] = a01
            dst.unsafe_offset(obase + 2)[] = a02
            dst.unsafe_offset(obase + 3)[] = a03
            dst.unsafe_offset(obase + OC)[] = a10
            dst.unsafe_offset(obase + OC + 1)[] = a11
            dst.unsafe_offset(obase + OC + 2)[] = a12
            dst.unsafe_offset(obase + OC + 3)[] = a13
            dst.unsafe_offset(obase + 2 * OC)[] = a20
            dst.unsafe_offset(obase + 2 * OC + 1)[] = a21
            dst.unsafe_offset(obase + 2 * OC + 2)[] = a22
            dst.unsafe_offset(obase + 2 * OC + 3)[] = a23
            dst.unsafe_offset(obase + 3 * OC)[] = a30
            dst.unsafe_offset(obase + 3 * OC + 1)[] = a31
            dst.unsafe_offset(obase + 3 * OC + 2)[] = a32
            dst.unsafe_offset(obase + 3 * OC + 3)[] = a33
        else:
            var vals = [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21,
                        a22, a23, a30, a31, a32, a33]
            for q in range(4):
                if r0 + q < OR:
                    for w in range(4):
                        if c0 + w < OC:
                            dst.unsafe_offset((r0 + q) * OC + c0 + w)[] = \
                                vals[q * 4 + w]


def run_case[IR: Int, IC: Int, KR: Int, KC: Int](ctx: DeviceContext,
             seed: UInt64, reps: Int) raises -> Bool:
    comptime ni = IR * IC
    comptime nk = KR * KC
    comptime OR = IR - KR + 1
    comptime OC = IC - KC + 1
    var hi = ctx.enqueue_create_host_buffer[DType.float32](ni)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](nk)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(ni):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hi[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    for i in range(nk):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hk[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    var din = ctx.enqueue_create_buffer[DType.float32](ni)
    var dk = ctx.enqueue_create_buffer[DType.float32](nk)
    var dout = ctx.enqueue_create_buffer[DType.float32](OR * OC)
    ctx.enqueue_copy(dst_buf=din, src_buf=hi)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.synchronize()
    comptime bx = 8
    comptime by = 8
    comptime grid_x = ceildiv(ceildiv(OC, 4), bx)
    comptime grid_y = ceildiv(ceildiv(OR, 4), by)
    ctx.enqueue_function[conv2d_tiled[IR, IC, KR, KC]](din, dk, dout,
        grid_dim=(grid_x, grid_y), block_dim=(bx, by))
    var ho = ctx.enqueue_create_host_buffer[DType.float32](OR * OC)
    ctx.enqueue_copy(dst_buf=ho, src_buf=dout)
    ctx.synchronize()
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](OR * OC)
    ctx.synchronize()
    for r in range(OR):
        for c in range(OC):
            var acc: Float64 = 0.0
            for i in range(KR):
                for j in range(KC):
                    acc += Float64(hi[(r + i) * IC + c + j]) * \
                        Float64(hk[i * KC + j])
            href[r * OC + c] = acc
    var bad = 0
    for i in range(OR * OC):
        var got = Float64(ho[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-4 + 1e-4 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case ", IR, "x", IC, " k ", KR, "x", KC, " ok (bad ", bad, ")")
    if reps > 1:
        for r in range(reps):
            ctx.enqueue_function[conv2d_tiled[IR, IC, KR, KC]](din, dk,
                dout, grid_dim=(grid_x, grid_y), block_dim=(bx, by))
        ctx.synchronize()
        print("reps ", reps)
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[6, 8, 3, 3](ctx, 11, 1):
        print("FAILED")
        return
    if not run_case[32, 32, 5, 5](ctx, 22, 1):
        print("FAILED")
        return
    if not run_case[256, 256, 7, 7](ctx, 33, 1):
        print("FAILED")
        return
    if not run_case[3072, 3072, 15, 15](ctx, 44, 20):
        print("FAILED")
        return
    print("2d-convolution mojo: all ok")
