# 2D max pooling (LeetGPU #42) — Modular Mojo GPU kernel on the GB10.
# NCHW max_pool2d with kernel_size/stride/padding: out dims
# (H+2p-k)//s + 1; OOB window positions skipped (1e30 start, same as the
# phase-1 CUDA kernel). One thread per output element. Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx


def maxpool_kernel(x: Pointer[Float32, MutAnyOrigin],
                   o: Pointer[Float32, MutAnyOrigin],
                   n: Int32, c: Int32, h: Int32, w: Int32,
                   k: Int32, s: Int32, p: Int32):
    var oc = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var orow = Int(block_idx.y) * Int(block_dim.y) + Int(thread_idx.y)
    var ho = (Int(h) + 2 * Int(p) - Int(k)) // Int(s) + 1
    var wo = (Int(w) + 2 * Int(p) - Int(k)) // Int(s) + 1
    if orow < ho and oc < wo:
        var pc = Int(block_idx.z)
        var mx: Float32 = -1e30
        for ki in range(Int(k)):
            var hh = orow * Int(s) - Int(p) + ki
            if hh >= 0 and hh < Int(h):
                for kj in range(Int(k)):
                    var ww = oc * Int(s) - Int(p) + kj
                    if ww >= 0 and ww < Int(w):
                        var v = x.unsafe_offset((pc * Int(h) + hh) * Int(w) + ww)[]
                        if v > mx:
                            mx = v
        o.unsafe_offset((pc * ho + orow) * wo + oc)[] = mx


def run_case[n: Int, c: Int, h: Int, w: Int, k: Int, s: Int, p: Int](
        ctx: DeviceContext, seed: UInt64) raises -> Bool:
    comptime ni = n * c * h * w
    comptime ho = (h + 2 * p - k) // s + 1
    comptime wo = (w + 2 * p - k) // s + 1
    comptime no = n * c * ho * wo
    var hx = ctx.enqueue_create_host_buffer[DType.float32](ni)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(ni):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    var dx = ctx.enqueue_create_buffer[DType.float32](ni)
    var dout = ctx.enqueue_create_buffer[DType.float32](no)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[maxpool_kernel](dx, dout, Int32(n), Int32(c),
        Int32(h), Int32(w), Int32(k), Int32(s), Int32(p),
        grid_dim=(ceildiv(wo, 16), ceildiv(ho, 16), n * c),
        block_dim=(16, 16, 1))
    var hoo = ctx.enqueue_create_host_buffer[DType.float32](no)
    ctx.enqueue_copy(dst_buf=hoo, src_buf=dout)
    ctx.synchronize()
    # host reference
    var bad = 0
    for pc in range(n * c):
        for i in range(ho):
            for j in range(wo):
                var mx: Float64 = -1e30
                for ki in range(k):
                    var hh = i * s - p + ki
                    if hh >= 0 and hh < h:
                        for kj in range(k):
                            var ww = j * s - p + kj
                            if ww >= 0 and ww < w:
                                var v = Float64(hx[(pc * h + hh) * w + ww])
                                if v > mx:
                                    mx = v
                var got = Float64(hoo[(pc * ho + i) * wo + j])
                if got != mx:
                    bad += 1
                    if bad <= 3:
                        print("  [", pc, i, j, "] got ", got, " want ", mx)
    print("case n=", n, " c=", c, " h=", h, " w=", w, " k=", k, " s=", s,
          " p=", p, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 1, 4, 4, 2, 2, 0](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[1, 1, 4, 4, 3, 1, 1](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[2, 3, 8, 8, 2, 2, 0](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[1, 2, 7, 5, 3, 2, 1](ctx, 0x4444444):
        print("FAILED")
        return
    print("2d-max-pooling mojo: all ok")
