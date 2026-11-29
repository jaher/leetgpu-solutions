# Gaussian blur (LeetGPU #28) — Modular Mojo GPU kernel on the GB10.
# conv2d with SAME padding (k//2), single channel, arbitrary kernel:
# out[r,c] = sum_{i,j} in[r+i-ph, c+j-pw]*k[i,j], zero outside.
# Mojo 1.2.0, max.gpu API. One thread per output element, MAC loop over
# the kernel window with per-index bounds guards (same structure as the
# phase-1 CUDA kernel).
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def blur_kernel(inp: Pointer[Float32, MutAnyOrigin],
                k: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                h: Int32, w: Int32, kh: Int32, kw: Int32):
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var r = Int(block_idx.y) * Int(block_dim.y) + Int(thread_idx.y)
    if r < Int(h) and c < Int(w):
        var ph = Int(kh) // 2
        var pw = Int(kw) // 2
        var acc: Float32 = Float32(0.0)
        for i in range(Int(kh)):
            var y = r + i - ph
            if y >= 0 and y < Int(h):
                var in_row = y * Int(w)
                var k_row = i * Int(kw)
                for j in range(Int(kw)):
                    var x = c + j - pw
                    if x >= 0 and x < Int(w):
                        acc += inp.unsafe_offset(in_row + x)[] * k.unsafe_offset(k_row + j)[]
        dst.unsafe_offset(r * Int(w) + c)[] = acc


def run_case[h: Int, w: Int, kh: Int, kw: Int](ctx: DeviceContext,
              seed: UInt64) raises -> Bool:
    comptime ni = h * w
    comptime nk = kh * kw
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
    var dout = ctx.enqueue_create_buffer[DType.float32](ni)
    ctx.enqueue_copy(dst_buf=din, src_buf=hi)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_function[blur_kernel](din, dk, dout, Int32(h), Int32(w),
        Int32(kh), Int32(kw),
        grid_dim=(ceildiv(w, 16), ceildiv(h, 16)), block_dim=(16, 16))
    var ho = ctx.enqueue_create_host_buffer[DType.float32](ni)
    ctx.enqueue_copy(dst_buf=ho, src_buf=dout)
    ctx.synchronize()
    var ph = kh // 2
    var pw = kw // 2
    var worst: Float64 = 0.0
    for r in range(h):
        for c in range(w):
            var acc: Float64 = 0.0
            for i in range(kh):
                var y = r + i - ph
                if y >= 0 and y < h:
                    for j in range(kw):
                        var x = c + j - pw
                        if x >= 0 and x < w:
                            acc += Float64(hi[y * w + x]) * Float64(hk[i * kw + j])
            var err = Float64(ho[r * w + c]) - acc
            if err < 0: err = -err
            if err > worst: worst = err
    print("case ", h, "x", w, " k=", kh, "x", kw, " ok (worst ", worst, ")")
    return worst < 1e-3


def main() raises:
    var ctx = DeviceContext()
    if not run_case[4, 4, 3, 3](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[5, 7, 1, 1](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[8, 8, 5, 3](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[64, 64, 7, 7](ctx, 0x4444444):
        print("FAILED")
        return
    if not run_case[33, 40, 4, 6](ctx, 0x5555555):
        print("FAILED")
        return
    print("gaussian-blur mojo: all ok")
