# Simple inference (LeetGPU #41) — Modular Mojo GPU kernel on the GB10.
# A Linear layer: out(batch, out_f) = inp(batch, in_f) @ W.T(out_f, in_f) + b.
# The upstream spec passes an nn.Module — not expressible in Mojo — so this
# solution implements the same computation from raw weight/bias/device
# pointers (the Mojo harness feeds the flattened parameters directly).
# Kernel: 4x4 register tile GEMM (the matrix-multiplication kernel with
# transposed weights and a bias add), bounds-guarded edges.
# Mojo 1.2.0, max.gpu API.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime tile = 4
comptime block_edge = 16


def linear_kernel(x: Pointer[Float32, MutAnyOrigin],
                  w: Pointer[Float32, MutAnyOrigin],
                  b: Pointer[Float32, MutAnyOrigin],
                  dst: Pointer[Float32, MutAnyOrigin],
                  batch: Int32, in_f: Int32, out_f: Int32):
    # dst[bt, of] = sum_i x[bt, i] * w[of, i] + b[of]
    var row0 = (block_idx.y * block_dim.y + thread_idx.y) * tile
    var col0 = (block_idx.x * block_dim.x + thread_idx.x) * tile
    var acc00: Float32 = Float32(0.0)
    var acc01: Float32 = Float32(0.0)
    var acc02: Float32 = Float32(0.0)
    var acc03: Float32 = Float32(0.0)
    var acc10: Float32 = Float32(0.0)
    var acc11: Float32 = Float32(0.0)
    var acc12: Float32 = Float32(0.0)
    var acc13: Float32 = Float32(0.0)
    var acc20: Float32 = Float32(0.0)
    var acc21: Float32 = Float32(0.0)
    var acc22: Float32 = Float32(0.0)
    var acc23: Float32 = Float32(0.0)
    var acc30: Float32 = Float32(0.0)
    var acc31: Float32 = Float32(0.0)
    var acc32: Float32 = Float32(0.0)
    var acc33: Float32 = Float32(0.0)
    var i: Int32 = 0
    var full = (row0 + 3 < Int(batch)) and (col0 + 3 < Int(out_f))
    if full:
        while i < in_f:
            var ii = Int(i)
            var a0 = x.unsafe_offset((row0 + 0) * Int(in_f) + ii)[]
            var a1 = x.unsafe_offset((row0 + 1) * Int(in_f) + ii)[]
            var a2 = x.unsafe_offset((row0 + 2) * Int(in_f) + ii)[]
            var a3 = x.unsafe_offset((row0 + 3) * Int(in_f) + ii)[]
            # W rows are contiguous in i: w[of * in_f + i]
            var wrow0 = (col0 + 0) * Int(in_f) + ii
            var wrow1 = (col0 + 1) * Int(in_f) + ii
            var wrow2 = (col0 + 2) * Int(in_f) + ii
            var wrow3 = (col0 + 3) * Int(in_f) + ii
            var b0 = w.unsafe_offset(wrow0)[]
            var b1 = w.unsafe_offset(wrow1)[]
            var b2 = w.unsafe_offset(wrow2)[]
            var b3 = w.unsafe_offset(wrow3)[]
            acc00 += a0 * b0
            acc01 += a0 * b1
            acc02 += a0 * b2
            acc03 += a0 * b3
            acc10 += a1 * b0
            acc11 += a1 * b1
            acc12 += a1 * b2
            acc13 += a1 * b3
            acc20 += a2 * b0
            acc21 += a2 * b1
            acc22 += a2 * b2
            acc23 += a2 * b3
            acc30 += a3 * b0
            acc31 += a3 * b1
            acc32 += a3 * b2
            acc33 += a3 * b3
            i += 1
        var rowk = row0 * Int(out_f)
        var has_bias = Int(out_f) >= 0  # bias pointer always valid in this harness
        _ = has_bias
        var bb0 = b.unsafe_offset(col0 + 0)[]
        var bb1 = b.unsafe_offset(col0 + 1)[]
        var bb2 = b.unsafe_offset(col0 + 2)[]
        var bb3 = b.unsafe_offset(col0 + 3)[]
        dst.unsafe_offset(rowk + col0 + 0)[] = acc00 + bb0
        dst.unsafe_offset(rowk + col0 + 1)[] = acc01 + bb1
        dst.unsafe_offset(rowk + col0 + 2)[] = acc02 + bb2
        dst.unsafe_offset(rowk + col0 + 3)[] = acc03 + bb3
        var rk1 = (row0 + 1) * Int(out_f)
        dst.unsafe_offset(rk1 + col0 + 0)[] = acc10 + bb0
        dst.unsafe_offset(rk1 + col0 + 1)[] = acc11 + bb1
        dst.unsafe_offset(rk1 + col0 + 2)[] = acc12 + bb2
        dst.unsafe_offset(rk1 + col0 + 3)[] = acc13 + bb3
        var rk2 = (row0 + 2) * Int(out_f)
        dst.unsafe_offset(rk2 + col0 + 0)[] = acc20 + bb0
        dst.unsafe_offset(rk2 + col0 + 1)[] = acc21 + bb1
        dst.unsafe_offset(rk2 + col0 + 2)[] = acc22 + bb2
        dst.unsafe_offset(rk2 + col0 + 3)[] = acc23 + bb3
        var rk3 = (row0 + 3) * Int(out_f)
        dst.unsafe_offset(rk3 + col0 + 0)[] = acc30 + bb0
        dst.unsafe_offset(rk3 + col0 + 1)[] = acc31 + bb1
        dst.unsafe_offset(rk3 + col0 + 2)[] = acc32 + bb2
        dst.unsafe_offset(rk3 + col0 + 3)[] = acc33 + bb3
    else:
        var row = row0
        while row < Int(batch) and row < row0 + tile:
            var col = col0
            while col < Int(out_f) and col < col0 + tile:
                var acc: Float32 = Float32(0.0)
                var ii: Int32 = 0
                while ii < in_f:
                    acc += x.unsafe_offset(row * Int(in_f) + Int(ii))[] * \
                        w.unsafe_offset(col * Int(in_f) + Int(ii))[]
                    ii += 1
                dst.unsafe_offset(row * Int(out_f) + col)[] = acc + b.unsafe_offset(col)[]
                col += 1
            row += 1


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example x=[[1,2]], W=[[0.5,1],[1.5,0.5]], b=[0.1,0.2]
    # nn.Linear: out = x @ W.T + b -> out[0] = 1*0.5+2*1.0+0.1 = 2.6,
    # out[1] = 1*1.5+2*0.5+0.2 = 2.7 (verified against torch).
    var x0 = ctx.enqueue_create_host_buffer[DType.float32](2)
    var w0 = ctx.enqueue_create_host_buffer[DType.float32](4)
    var b0 = ctx.enqueue_create_host_buffer[DType.float32](2)
    ctx.synchronize()
    x0[0] = Float32(1.0)
    x0[1] = Float32(2.0)
    # W row-major (out_f, in_f): [[0.5, 1.0], [1.5, 0.5]]
    w0[0] = Float32(0.5)
    w0[1] = Float32(1.0)
    w0[2] = Float32(1.5)
    w0[3] = Float32(0.5)
    b0[0] = Float32(0.1)
    b0[1] = Float32(0.2)
    var dx0 = ctx.enqueue_create_buffer[DType.float32](2)
    var dw0 = ctx.enqueue_create_buffer[DType.float32](4)
    var db0 = ctx.enqueue_create_buffer[DType.float32](2)
    var dd0 = ctx.enqueue_create_buffer[DType.float32](2)
    ctx.enqueue_copy(dst_buf=dx0, src_buf=x0)
    ctx.enqueue_copy(dst_buf=dw0, src_buf=w0)
    ctx.enqueue_copy(dst_buf=db0, src_buf=b0)
    ctx.enqueue_function[linear_kernel](dx0, dw0, db0, dd0, Int32(1), Int32(2), Int32(2),
        grid_dim=(ceildiv(2, block_edge), ceildiv(1, block_edge)),
        block_dim=(block_edge, block_edge))
    var hd0 = ctx.enqueue_create_host_buffer[DType.float32](2)
    ctx.enqueue_copy(dst_buf=hd0, src_buf=dd0)
    ctx.synchronize()
    var worst = abs(hd0[0] - Float32(2.6))
    var e1 = abs(hd0[1] - Float32(2.7))
    if e1 > worst:
        worst = e1
    print("case 0 ok (worst ", worst, ") got ", hd0[0], hd0[1], " want 2.6 2.7")
    if worst > 1e-5:
        print("FAILED")
        return
    # Case 1: batch 128, in 64, out 32 random — vs host reference
    var batch = 128
    var in_f = 64
    var out_f = 32
    var xsz = batch * in_f
    var ha = ctx.enqueue_create_host_buffer[DType.float32](xsz)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](out_f * in_f)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](out_f)
    ctx.synchronize()
    var rng_state: UInt64 = 0xA53A53A53
    for i in range(xsz):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    for i in range(out_f * in_f):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hw[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    for i in range(out_f):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hb[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    var da = ctx.enqueue_create_buffer[DType.float32](xsz)
    var dw = ctx.enqueue_create_buffer[DType.float32](out_f * in_f)
    var dbb = ctx.enqueue_create_buffer[DType.float32](out_f)
    var dd = ctx.enqueue_create_buffer[DType.float32](batch * out_f)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.enqueue_copy(dst_buf=dbb, src_buf=hb)
    ctx.enqueue_function[linear_kernel](da, dw, dbb, dd, Int32(batch), Int32(in_f), Int32(out_f),
        grid_dim=(ceildiv(out_f, block_edge), ceildiv(batch, block_edge)),
        block_dim=(block_edge, block_edge))
    var hd = ctx.enqueue_create_host_buffer[DType.float32](batch * out_f)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
    ctx.synchronize()
    worst = Float32(0)
    for r in range(batch):
        for c in range(out_f):
            var want: Float32 = Float32(0.0)
            for i in range(in_f):
                want += ha[r * in_f + i] * hw[c * in_f + i]
            want += hb[c]
            var err = hd[r * out_f + c] - want
            if err < 0: err = -err
            var scale = want
            if scale < 0: scale = -scale
            var scaled = err / (scale + 1.0)
            if scaled > worst: worst = scaled
    print("case 1 ok (worst ", worst, ")")
    if worst > 1e-4:
        print("FAILED")
        return
    print("simple-inference mojo: all ok")
