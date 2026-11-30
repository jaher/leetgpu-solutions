# 3D convolution (LeetGPU #11) — Modular Mojo GPU kernel on the GB10.
# Valid 3-D cross-correlation, stride 1, depth-major layout:
# out[z,y,x] = sum_{dz,dy,dx} in[z+dz,y+dy,x+dx]*k[dz,dy,dx].
# Mojo 1.2.0, max.gpu API. One thread per output element, MAC loop over
# the kernel volume (same structure as the phase-1 CUDA kernel; the
# 5x5x5 perf shape reads row-contiguously within each kernel plane).
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def conv3d_tiled[id_: Int, ir: Int, ic: Int, kd: Int, kr: Int, kc: Int](
        inp: Pointer[Float32, MutAnyOrigin],
        k: Pointer[Float32, MutAnyOrigin],
        dst: Pointer[Float32, MutAnyOrigin]):
    var x0 = (Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)) * 4
    var y = Int(block_idx.y) * Int(block_dim.y) + Int(thread_idx.y)
    var z = Int(block_idx.z) * Int(block_dim.z) + Int(thread_idx.z)
    comptime od = id_ - kd + 1
    comptime orows = ir - kr + 1
    comptime ocols = ic - kc + 1
    if x0 < ocols and y < orows and z < od:
        var a0: Float32 = 0.0
        var a1: Float32 = 0.0
        var a2: Float32 = 0.0
        var a3: Float32 = 0.0
        for dz in range(kd):
            var in_z = (z + dz) * ir * ic + y * ic + x0
            var k_z = dz * kr * kc
            for dy in range(kr):
                var in_row = in_z + dy * ic
                var k_row = k_z + dy * kc
                for dx in range(kc):
                    var k0 = k.unsafe_offset(k_row + dx)[]
                    a0 += inp.unsafe_offset(in_row + dx)[] * k0
                    a1 += inp.unsafe_offset(in_row + dx + 1)[] * k0
                    a2 += inp.unsafe_offset(in_row + dx + 2)[] * k0
                    a3 += inp.unsafe_offset(in_row + dx + 3)[] * k0
        var obase = (z * orows + y) * ocols + x0
        if x0 + 3 < ocols:
            dst.unsafe_offset(obase)[] = a0
            dst.unsafe_offset(obase + 1)[] = a1
            dst.unsafe_offset(obase + 2)[] = a2
            dst.unsafe_offset(obase + 3)[] = a3
        else:
            var vals = [a0, a1, a2, a3]
            for w in range(4):
                if x0 + w < ocols:
                    dst.unsafe_offset(obase + w)[] = vals[w]


def run_case[id_: Int, ir: Int, ic: Int, kd: Int, kr: Int, kc: Int](
        ctx: DeviceContext, seed: UInt64, reps: Int) raises -> Bool:
    comptime ni = id_ * ir * ic
    comptime nk = kd * kr * kc
    comptime od = id_ - kd + 1
    comptime orows = ir - kr + 1
    comptime ocols = ic - kc + 1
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
    var dout = ctx.enqueue_create_buffer[DType.float32](od * orows * ocols)
    ctx.enqueue_copy(dst_buf=din, src_buf=hi)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    comptime tiles_x = ceildiv(ocols, 4)
    comptime bx = 32
    comptime by = 8
    comptime gx = ceildiv(tiles_x, bx)
    comptime gy = ceildiv(orows, by)
    ctx.enqueue_function[conv3d_tiled[id_, ir, ic, kd, kr, kc]](din, dk, dout,
        grid_dim=(gx, gy, od), block_dim=(bx, by, 1))
    var ho = ctx.enqueue_create_host_buffer[DType.float32](od * orows * ocols)
    ctx.enqueue_copy(dst_buf=ho, src_buf=dout)
    ctx.synchronize()
    # fp64 host reference
    var worst: Float64 = 0.0
    for z in range(od):
        for y in range(orows):
            for x in range(ocols):
                var acc: Float64 = 0.0
                for dz in range(kd):
                    var in_z = (z + dz) * ir * ic
                    var k_z = dz * kr * kc
                    for dy in range(kr):
                        var in_base = in_z + (y + dy) * ic + x
                        var k_base = k_z + dy * kc
                        for dx in range(kc):
                            acc += Float64(hi[in_base + dx]) * Float64(hk[k_base + dx])
                var err = Float64(ho[z * orows * ocols + y * ocols + x]) - acc
                if err < 0: err = -err
                if err > worst: worst = err
    print("case ", id_, "x", ir, "x", ic, " k=", kd, "x", kr, "x", kc,
          " ok (worst ", worst, ")")
    if reps > 1:
        for r in range(reps):
            ctx.enqueue_function[conv3d_tiled[id_, ir, ic, kd, kr, kc]](din,
                dk, dout, grid_dim=(gx, gy, od), block_dim=(bx, by, 1))
        ctx.synchronize()
        print("reps ", reps)
    return worst < 1e-4


def main() raises:
    var ctx = DeviceContext()
    if not run_case[4, 4, 4, 1, 1, 1](ctx, 0x1111111, 1):
        print("FAILED")
        return
    if not run_case[4, 4, 4, 4, 4, 4](ctx, 0x2222222, 1):
        print("FAILED")
        return
    if not run_case[6, 5, 7, 2, 3, 2](ctx, 0x3333333, 1):
        print("FAILED")
        return
    if not run_case[32, 32, 32, 3, 3, 3](ctx, 0x4444444, 1):
        print("FAILED")
        return
    if not run_case[64, 48, 40, 5, 5, 5](ctx, 0x5555555, 1):
        print("FAILED")
        return
    if not run_case[256, 128, 128, 5, 5, 5](ctx, 0x6666666, 20):
        print("FAILED")
        return
    print("3d-convolution mojo: all ok")
