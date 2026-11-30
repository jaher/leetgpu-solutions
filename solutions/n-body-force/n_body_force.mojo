# N-body Gravitational Force (LeetGPU #101) — Modular Mojo GPU kernel
# on the GB10. One THREAD per target body i: scalar fp64 loop over all
# N sources (r diff, softened 3/2-power denominator, mass-weighted
# accumulate); the j==i term is zero naturally (r diff = 0). Handmade
# cases are filled inline in run_case via a mode switch (List/
# InlineArray unavailable in Mojo 1.2 — grouped-gemm #99 lesson);
# random cases via the LCG in the harness ranges. fp64 host reference.
# Mojo 1.2.0, max.gpu.
from std.math import sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def nbody_kernel(p: Pointer[Float32, MutAnyOrigin],
                 m: Pointer[Float32, MutAnyOrigin],
                 f: Pointer[Float32, MutAnyOrigin],
                 N: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(N):
        var xi = Float64(p.unsafe_offset(i * 3)[])
        var yi = Float64(p.unsafe_offset(i * 3 + 1)[])
        var zi = Float64(p.unsafe_offset(i * 3 + 2)[])
        var fx: Float64 = 0.0
        var fy: Float64 = 0.0
        var fz: Float64 = 0.0
        var k: Int = 0
        while k < Int(N):
            var rx = Float64(p.unsafe_offset(k * 3)[]) - xi
            var ry = Float64(p.unsafe_offset(k * 3 + 1)[]) - yi
            var rz = Float64(p.unsafe_offset(k * 3 + 2)[]) - zi
            var d2 = rx * rx + ry * ry + rz * rz + 1e-6
            var denom = d2 * sqrt(d2)
            var w = Float64(m.unsafe_offset(k)[]) / denom
            fx += w * rx
            fy += w * ry
            fz += w * rz
            k += 1
        f.unsafe_offset(i * 3)[] = Float32(fx)
        f.unsafe_offset(i * 3 + 1)[] = Float32(fy)
        f.unsafe_offset(i * 3 + 2)[] = Float32(fz)


def run_case[N: Int](ctx: DeviceContext, seed: UInt64,
        mode: Int) raises -> Bool:
    # mode 0: single body (1,2,3)/(1.5)
    # mode 1: two bodies (-3,0,0)/(0,0,0), masses (1,2)
    # mode 2: three bodies (-1,2,0.5)/(0,0,0)/(2.5,-1.5,1), masses (3,0.5,2)
    # mode 3: four coincident bodies at origin, masses (1,2,3,4)
    # mode 4: statement example (0,0,0)/(0,3,4), masses (2,1)
    # mode 5: LCG random (uses N)
    comptime n3 = N * 3
    var hp = ctx.enqueue_create_host_buffer[DType.float32](n3)
    var hm = ctx.enqueue_create_host_buffer[DType.float32](N)
    var hf = ctx.enqueue_create_host_buffer[DType.float32](n3)
    ctx.synchronize()
    if mode == 0:
        hp[0] = 1.0
        hp[1] = 2.0
        hp[2] = 3.0
        hm[0] = 1.5
    elif mode == 1:
        hp[0] = -3.0
        hp[1] = 0.0
        hp[2] = 0.0
        hp[3] = 0.0
        hp[4] = 0.0
        hp[5] = 0.0
        hm[0] = 1.0
        hm[1] = 2.0
    elif mode == 2:
        hp[0] = -1.0
        hp[1] = 2.0
        hp[2] = 0.5
        hp[3] = 0.0
        hp[4] = 0.0
        hp[5] = 0.0
        hp[6] = 2.5
        hp[7] = -1.5
        hp[8] = 1.0
        hm[0] = 3.0
        hm[1] = 0.5
        hm[2] = 2.0
    elif mode == 3:
        for i in range(n3):
            hp[i] = 0.0
        hm[0] = 1.0
        hm[1] = 2.0
        hm[2] = 3.0
        hm[3] = 4.0
    elif mode == 4:
        hp[0] = 0.0
        hp[1] = 0.0
        hp[2] = 0.0
        hp[3] = 0.0
        hp[4] = 3.0
        hp[5] = 4.0
        hm[0] = 2.0
        hm[1] = 1.0
    else:
        var rng_state: UInt64 = seed
        for i in range(n3):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hp[i] = Float32((rng_state >> 33) % 10000) / 1000.0 - 5.0
        for i in range(N):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hm[i] = Float32((rng_state >> 33) % 1500) / 1000.0 + 0.5
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](n3)
    ctx.synchronize()
    for i in range(N):
        var xi = Float64(hp[i * 3])
        var yi = Float64(hp[i * 3 + 1])
        var zi = Float64(hp[i * 3 + 2])
        var fx: Float64 = 0.0
        var fy: Float64 = 0.0
        var fz: Float64 = 0.0
        for k in range(N):
            var rx = Float64(hp[k * 3]) - xi
            var ry = Float64(hp[k * 3 + 1]) - yi
            var rz = Float64(hp[k * 3 + 2]) - zi
            var d2 = rx * rx + ry * ry + rz * rz + 1e-6
            var denom = d2 * sqrt(d2)
            var w = Float64(hm[k]) / denom
            fx += w * rx
            fy += w * ry
            fz += w * rz
        href[i * 3] = fx
        href[i * 3 + 1] = fy
        href[i * 3 + 2] = fz
    var dp = ctx.enqueue_create_buffer[DType.float32](n3)
    var dm = ctx.enqueue_create_buffer[DType.float32](N)
    var df = ctx.enqueue_create_buffer[DType.float32](n3)
    ctx.enqueue_copy(dst_buf=dp, src_buf=hp)
    ctx.enqueue_copy(dst_buf=dm, src_buf=hm)
    ctx.synchronize()
    ctx.enqueue_function[nbody_kernel](dp, dm, df, Int32(N), grid_dim=N,
        block_dim=1)
    ctx.enqueue_copy(dst_buf=hf, src_buf=df)
    ctx.synchronize()
    var bad = 0
    for i in range(n3):
        var got = Float64(hf[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-4 + 1e-4 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case N=", N, " mode=", mode, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[2](ctx, 0, 1):
        print("FAILED")
        return
    if not run_case[3](ctx, 0, 2):
        print("FAILED")
        return
    if not run_case[4](ctx, 0, 3):
        print("FAILED")
        return
    if not run_case[2](ctx, 0, 4):
        print("FAILED")
        return
    if not run_case[16](ctx, 0x1111111, 5):
        print("FAILED")
        return
    if not run_case[256](ctx, 0x2222222, 5):
        print("FAILED")
        return
    if not run_case[30](ctx, 0x3333333, 5):
        print("FAILED")
        return
    print("n-body-force mojo: all ok")
