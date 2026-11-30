# SwiGLU MLP block (LeetGPU #84) — Modular Mojo GPU kernels on the GB10.
# output = (SiLU(x·W_gate) ⊙ (x·W_up))·W_down, weights (in,out)
# row-major. Stage 1: one thread per (m, f) computes gate AND up
# (shared x row, fp64 accumulate over d), applies SiLU(gate)*up, stores
# h (M,F) fp32. Stage 2: one thread per (m, d) folds h·W_down in fp64.
# No atomics (one owner per element). The fp64 host reference reuses
# the same math serially. Mojo 1.2.0, max.gpu.
from std.math import exp
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def stage1_kernel(x: Pointer[Float32, MutAnyOrigin],
                  wg: Pointer[Float32, MutAnyOrigin],
                  wu: Pointer[Float32, MutAnyOrigin],
                  h: Pointer[Float32, MutAnyOrigin],
                  M: Int32, D: Int32, F: Int32):
    var m = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var f = Int(block_idx.y)
    if m < Int(M) and f < Int(F):
        var ag: Float64 = 0.0
        var au: Float64 = 0.0
        var d: Int = 0
        while d < Int(D):
            var xv = Float64(x.unsafe_offset(m * Int(D) + d)[])
            ag += xv * Float64(wg.unsafe_offset(d * Int(F) + f)[])
            au += xv * Float64(wu.unsafe_offset(d * Int(F) + f)[])
            d += 1
        var sg = ag / (1.0 + exp(-ag))
        h.unsafe_offset(m * Int(F) + f)[] = Float32(sg * au)


def stage2_kernel(h: Pointer[Float32, MutAnyOrigin],
                  wd: Pointer[Float32, MutAnyOrigin],
                  o: Pointer[Float32, MutAnyOrigin],
                  M: Int32, F: Int32, D: Int32):
    var m = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var d = Int(block_idx.y)
    if m < Int(M) and d < Int(D):
        var acc: Float64 = 0.0
        var f: Int = 0
        while f < Int(F):
            acc += Float64(h.unsafe_offset(m * Int(F) + f)[]) * Float64(
                wd.unsafe_offset(f * Int(D) + d)[])
            f += 1
        o.unsafe_offset(m * Int(D) + d)[] = Float32(acc)


def run_case[M: Int, D: Int, F: Int](ctx: DeviceContext,
        seed: UInt64) raises -> Bool:
    comptime nx = M * D
    comptime nf = M * F
    comptime nwg = 2 * D * F
    comptime nwd = F * D
    var hx = ctx.enqueue_create_host_buffer[DType.float32](nx)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](nwg)
    var hwd = ctx.enqueue_create_host_buffer[DType.float32](nwd)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](nx)
    var hh = ctx.enqueue_create_host_buffer[DType.float32](nf)
    var hwu = ctx.enqueue_create_host_buffer[DType.float32](D * F)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(nx):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Float32((rng_state >> 33) % 1000) / 1000.0 - 0.5
    for i in range(nwg):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hw[i] = Float32((rng_state >> 33) % 1000) / 1000.0 - 0.5
    for i in range(nwd):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hwd[i] = Float32((rng_state >> 33) % 1000) / 1000.0 - 0.5
    # wu slice AFTER hw is filled (a copy placed before the fill loop
    # gave hwu = uninitialized memory → h all zeros)
    for i in range(D * F):
        hwu[i] = hw[D * F + i]
    # fp64 host reference (stage 1 serial per (m,f), stage 2 per (m,d))
    var href = ctx.enqueue_create_host_buffer[DType.float64](nx)
    ctx.synchronize()
    for m in range(M):
        for f in range(F):
            var ag: Float64 = 0.0
            var au: Float64 = 0.0
            for d in range(D):
                var xv = Float64(hx[m * D + d])
                ag += xv * Float64(hw[d * F + f])
                au += xv * Float64(hw[D * F + d * F + f])
            hh[m * F + f] = Float32(ag / (1.0 + exp(-ag)) * au)
    for m in range(M):
        for d in range(D):
            var acc: Float64 = 0.0
            for f in range(F):
                acc += Float64(hh[m * F + f]) * Float64(hwd[f * D + d])
            href[m * D + d] = acc
    var dx = ctx.enqueue_create_buffer[DType.float32](nx)
    var dwg = ctx.enqueue_create_buffer[DType.float32](D * F)
    var dwu = ctx.enqueue_create_buffer[DType.float32](D * F)
    var dwd = ctx.enqueue_create_buffer[DType.float32](nwd)
    var do_ = ctx.enqueue_create_buffer[DType.float32](nx)
    var dh = ctx.enqueue_create_buffer[DType.float32](nf)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dwg, src_buf=hw)
    ctx.enqueue_copy(dst_buf=dwu, src_buf=hwu)
    ctx.enqueue_copy(dst_buf=dwd, src_buf=hwd)
    ctx.synchronize()
    ctx.enqueue_function[stage1_kernel](dx, dwg, dwu, dh, Int32(M),
        Int32(D), Int32(F), grid_dim=(M, F), block_dim=1)
    ctx.enqueue_function[stage2_kernel](dh, dwd, do_, Int32(M), Int32(F),
        Int32(D), grid_dim=(M, D), block_dim=1)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(nx):
        var got = Float64(ho[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 2e-3 + 2e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case M=", M, " D=", D, " F=", F, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 2, 4](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[1, 1, 1](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[5, 7, 13](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[8, 16, 24](ctx, 0x4444444):
        print("FAILED")
        return
    if not run_case[32, 64, 128](ctx, 0x5555555):
        print("FAILED")
        return
    print("swiglu-mlp-block mojo: all ok")
