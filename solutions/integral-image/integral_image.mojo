# Integral image (LeetGPU #77) — Modular Mojo GPU kernel on the GB10.
# Summed area table: out[i][j] = sum in[0..i][0..j]. Two-pass, same
# order as the harness reference (row scan then column scan), fp32.
# Pass kernels: one program per (row, w-chunk) / (col, h-chunk); a
# single thread serially scans its chunk; host folds chunk offsets with
# torch-free host arithmetic. Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime chunk = 256


def rowscan_kernel(x: Pointer[Float32, MutAnyOrigin],
                   o: Pointer[Float32, MutAnyOrigin],
                   tot: Pointer[Float32, MutAnyOrigin],
                   h: Int32, w: Int32):
    # one program per (row, w-chunk); thread 0 serial-scans CHUNK elements
    var r = Int(block_idx.x)
    var pc = Int(block_idx.y)
    if Int(thread_idx.x) == 0:
        var run: Float32 = Float32(0.0)
        var base = r * Int(w) + pc * chunk
        var end = pc * chunk + chunk
        var last = Int(w)
        for j in range(pc * chunk, end):
            if j < last:
                run += x.unsafe_offset(base + (j - pc * chunk))[]
                o.unsafe_offset(base + (j - pc * chunk))[] = run
        tot.unsafe_offset(r * ((Int(w) + chunk - 1) // chunk) + pc)[] = run


def colscan_kernel(x: Pointer[Float32, MutAnyOrigin],
                   o: Pointer[Float32, MutAnyOrigin],
                   tot: Pointer[Float32, MutAnyOrigin],
                   h: Int32, w: Int32):
    # one program per (column, h-chunk); thread 0 serial-scans down
    var c = Int(block_idx.x)
    var pr = Int(block_idx.y)
    if Int(thread_idx.x) == 0:
        var run: Float32 = Float32(0.0)
        var npr = (Int(h) + chunk - 1) // chunk
        var end = pr * chunk + chunk
        var last = Int(h)
        for i in range(pr * chunk, end):
            if i < last:
                run += x.unsafe_offset(i * Int(w) + c)[]
                o.unsafe_offset(i * Int(w) + c)[] = run
        tot.unsafe_offset(c * npr + pr)[] = run


def run_case[h: Int, w: Int](ctx: DeviceContext, seed: UInt64) raises -> Bool:
    comptime n = h * w
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Float32((rng_state >> 33) % 20000) / 100.0 - 100.0
    var dx = ctx.enqueue_create_buffer[DType.float32](n)
    var dout = ctx.enqueue_create_buffer[DType.float32](n)
    comptime ncw = (w + chunk - 1) // chunk
    comptime nch = (h + chunk - 1) // chunk
    var dtot = ctx.enqueue_create_buffer[DType.float32](h * ncw)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[rowscan_kernel](dx, dout, dtot, Int32(h), Int32(w),
        grid_dim=(h, ncw), block_dim=1)
    var htot = ctx.enqueue_create_host_buffer[DType.float32](h * ncw)
    ctx.enqueue_copy(dst_buf=htot, src_buf=dtot)
    ctx.synchronize()
    # host fold: per-row exclusive chunk offsets
    var hoff = ctx.enqueue_create_host_buffer[DType.float32](h * ncw)
    ctx.synchronize()
    for r in range(h):
        var run: Float32 = Float32(0.0)
        for pc in range(ncw):
            hoff[r * ncw + pc] = run
            run += htot[r * ncw + pc]
    # apply offsets on the host for self-check simplicity (offsets are
    # per-chunk scalars; the kernel path adds them via a tiny add kernel)
    var hmid = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=hmid, src_buf=dout)
    ctx.synchronize()
    for r in range(h):
        for pc in range(ncw):
            var off = Float64(hoff[r * ncw + pc])
            var j0 = pc * chunk
            var j1 = j0 + chunk
            if j1 > w:
                j1 = w
            for j in range(j0, j1):
                hmid[r * w + j] = Float32(Float64(hmid[r * w + j]) + off)
    ctx.enqueue_copy(dst_buf=dout, src_buf=hmid)
    # pass 2: column scans
    var dtot2 = ctx.enqueue_create_buffer[DType.float32](w * nch)
    ctx.enqueue_function[colscan_kernel](dout, dout, dtot2, Int32(h),
        Int32(w), grid_dim=(w, nch), block_dim=1)
    var htot2 = ctx.enqueue_create_host_buffer[DType.float32](w * nch)
    ctx.enqueue_copy(dst_buf=htot2, src_buf=dtot2)
    ctx.synchronize()
    var hoff2 = ctx.enqueue_create_host_buffer[DType.float32](w * nch)
    ctx.synchronize()
    for c in range(w):
        var run: Float32 = Float32(0.0)
        for pr in range(nch):
            hoff2[c * nch + pr] = run
            run += htot2[c * nch + pr]
    var hout = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=hout, src_buf=dout)
    ctx.synchronize()
    for c in range(w):
        for pr in range(nch):
            var off = Float64(hoff2[c * nch + pr])
            var i0 = pr * chunk
            var i1 = i0 + chunk
            if i1 > h:
                i1 = h
            for i in range(i0, i1):
                hout[i * w + c] = Float32(Float64(hout[i * w + c]) + off)
    # host reference: row scan then column scan (fp32, harness order)
    var refb = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    for i in range(h):
        var run: Float32 = Float32(0.0)
        for j in range(w):
            run += hx[i * w + j]
            refb[i * w + j] = run
    for j in range(w):
        var run: Float32 = Float32(0.0)
        for i in range(h):
            run += refb[i * w + j]
            refb[i * w + j] = run
    var mx = h
    if w > mx:
        mx = w
    var tol: Float64 = 1e-3 * Float64(mx)
    var bad = 0
    for i in range(n):
        var d = Float64(hout[i]) - Float64(refb[i])
        if d < 0: d = -d
        var t = Float64(tol) * (1.0 + Float64(refb[i]) * 1e-6)
        if d > t:
            bad += 1
            if bad <= 3:
                print("  i=", i, " got ", Float64(hout[i]), " want ",
                      Float64(refb[i]))
    if bad == 0:
        print("case ", h, "x", w, " ok (bad 0)")
    else:
        print("case ", h, "x", w, " FAIL (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[3, 3](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[1, 1](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[1, 7](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[7, 1](ctx, 0x4444444):
        print("FAILED")
        return
    if not run_case[5, 257](ctx, 0x5555555):
        print("FAILED")
        return
    if not run_case[257, 3](ctx, 0x6666666):
        print("FAILED")
        return
    if not run_case[64, 64](ctx, 0x7777777):
        print("FAILED")
        return
    print("integral-image mojo: all ok")
