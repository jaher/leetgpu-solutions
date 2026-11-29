# 3D convolution (LeetGPU #11) — Modular Mojo GPU kernel on the GB10.
# Valid 3-D cross-correlation, stride 1, depth-major layout:
# out[z,y,x] = sum_{dz,dy,dx} in[z+dz,y+dy,x+dx]*k[dz,dy,dx].
# Mojo 1.2.0, max.gpu API. One thread per output element, MAC loop over
# the kernel volume (same structure as the phase-1 CUDA kernel; the
# 5x5x5 perf shape reads row-contiguously within each kernel plane).
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def conv3d_kernel(inp: Pointer[Float32, MutAnyOrigin],
                  k: Pointer[Float32, MutAnyOrigin],
                  dst: Pointer[Float32, MutAnyOrigin],
                  in_d: Int32, in_r: Int32, in_c: Int32,
                  kd: Int32, kr: Int32, kc: Int32):
    var oc = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var orow = Int(block_idx.y) * Int(block_dim.y) + Int(thread_idx.y)
    var oz = Int(block_idx.z) * Int(block_dim.z) + Int(thread_idx.z)
    var out_d = Int(in_d) - Int(kd) + 1
    var out_r = Int(in_r) - Int(kr) + 1
    var out_c = Int(in_c) - Int(kc) + 1
    if oc < out_c and orow < out_r and oz < out_d:
        var acc: Float32 = Float32(0.0)
        for dz in range(Int(kd)):
            var in_z = (oz + dz) * Int(in_r) * Int(in_c)
            var k_z = dz * Int(kr) * Int(kc)
            for dy in range(Int(kr)):
                var in_base = in_z + (orow + dy) * Int(in_c) + oc
                var k_base = k_z + dy * Int(kc)
                for dx in range(Int(kc)):
                    acc += inp.unsafe_offset(in_base + dx)[] * k.unsafe_offset(k_base + dx)[]
        dst.unsafe_offset(oz * out_r * out_c + orow * out_c + oc)[] = acc


def run_case[id_: Int, ir: Int, ic: Int, kd: Int, kr: Int, kc: Int](
        ctx: DeviceContext, seed: UInt64) raises -> Bool:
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
    ctx.enqueue_function[conv3d_kernel](din, dk, dout, Int32(id_), Int32(ir),
        Int32(ic), Int32(kd), Int32(kr), Int32(kc),
        grid_dim=(ceildiv(ocols, 8), ceildiv(orows, 8), ceildiv(od, 4)),
        block_dim=(8, 8, 4))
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
    return worst < 1e-4


def main() raises:
    var ctx = DeviceContext()
    if not run_case[4, 4, 4, 1, 1, 1](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[4, 4, 4, 4, 4, 4](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[6, 5, 7, 2, 3, 2](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[32, 32, 32, 3, 3, 3](ctx, 0x4444444):
        print("FAILED")
        return
    if not run_case[64, 48, 40, 5, 5, 5](ctx, 0x5555555):
        print("FAILED")
        return
    print("3d-convolution mojo: all ok")
