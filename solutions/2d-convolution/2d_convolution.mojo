# 2D convolution (LeetGPU #10) — Modular Mojo GPU kernel on the GB10.
# Valid cross-correlation, stride 1: out[r,c] = sum_{i,j} in[r+i,c+j]*k[i,j].
# Mojo 1.2.0, max.gpu API. One thread per output element, MAC loop over
# the kernel window reading the input row-contiguously (same structure as
# the phase-1 CUDA-core kernel; the 15x15 perf shape gets ~50% of the
# streaming peak through L2 reuse of the overlapping windows).
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def conv2d_kernel(inp: Pointer[Float32, MutAnyOrigin],
                  k: Pointer[Float32, MutAnyOrigin],
                  dst: Pointer[Float32, MutAnyOrigin],
                  in_rows: Int32, in_cols: Int32,
                  k_rows: Int32, k_cols: Int32):
    var oc = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var orow = Int(block_idx.y) * Int(block_dim.y) + Int(thread_idx.y)
    var out_rows = Int(in_rows) - Int(k_rows) + 1
    var out_cols = Int(in_cols) - Int(k_cols) + 1
    if orow < out_rows and oc < out_cols:
        var acc: Float32 = Float32(0.0)
        for i in range(Int(k_rows)):
            var in_base = (orow + i) * Int(in_cols) + oc
            var k_base = i * Int(k_cols)
            for j in range(Int(k_cols)):
                acc += inp.unsafe_offset(in_base + j)[] * k.unsafe_offset(k_base + j)[]
        dst.unsafe_offset(orow * out_cols + oc)[] = acc


def run_case[ir: Int, ic: Int, kr: Int, kc: Int](ctx: DeviceContext,
             seed: UInt64) raises -> Bool:
    comptime ni = ir * ic
    comptime nk = kr * kc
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
    var dout = ctx.enqueue_create_buffer[DType.float32](orows * ocols)
    ctx.enqueue_copy(dst_buf=din, src_buf=hi)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_function[conv2d_kernel](din, dk, dout, Int32(ir), Int32(ic),
        Int32(kr), Int32(kc),
        grid_dim=(ceildiv(ocols, 16), ceildiv(orows, 16)), block_dim=(16, 16))
    var ho = ctx.enqueue_create_host_buffer[DType.float32](orows * ocols)
    ctx.enqueue_copy(dst_buf=ho, src_buf=dout)
    ctx.synchronize()
    # fp64 host reference
    var worst: Float64 = 0.0
    for r in range(orows):
        for c in range(ocols):
            var acc: Float64 = 0.0
            for i in range(kr):
                var in_base = (r + i) * ic + c
                var k_base = i * kc
                for j in range(kc):
                    acc += Float64(hi[in_base + j]) * Float64(hk[k_base + j])
            var err = Float64(ho[r * ocols + c]) - acc
            if err < 0: err = -err
            if err > worst: worst = err
    print("case ", ir, "x", ic, " k=", kr, "x", kc, " ok (worst ", worst, ")")
    return worst < 1e-4


def main() raises:
    var ctx = DeviceContext()
    if not run_case[4, 4, 1, 1](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[4, 4, 4, 4](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[5, 7, 2, 3](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[32, 32, 3, 3](ctx, 0x4444444):
        print("FAILED")
        return
    if not run_case[64, 48, 5, 5](ctx, 0x5555555):
        print("FAILED")
        return
    if not run_case[256, 256, 7, 7](ctx, 0x6666666):
        print("FAILED")
        return
    print("2d-convolution mojo: all ok")
