# LoRA Linear (LeetGPU #85) — Modular Mojo GPU kernels on the GB10.
# out = x·W^T + s·(x·A^T)·B^T, weights (out, in) row-major. Kernel 1:
# one thread per (batch, rank) computes the low-rank hidden = x·A^T in
# fp64 (rank <= 256, cheap). Kernel 2: one thread per (batch, dout)
# folds the base x·W^T over d_in and the s·(hidden·B^T) over rank in
# one fp64 accumulator pair. No atomics (one owner per element).
# Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def hidden_kernel(x: Pointer[Float32, MutAnyOrigin],
                  a: Pointer[Float32, MutAnyOrigin],
                  h: Pointer[Float32, MutAnyOrigin],
                  batch: Int32, din: Int32, rank: Int32):
    var m = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var r = Int(block_idx.y)
    if m < Int(batch) and r < Int(rank):
        var acc: Float64 = 0.0
        var k: Int = 0
        while k < Int(din):
            acc += Float64(x.unsafe_offset(m * Int(din) + k)[]) * Float64(
                a.unsafe_offset(r * Int(din) + k)[])
            k += 1
        h.unsafe_offset(m * Int(rank) + r)[] = Float32(acc)


def out_kernel(x: Pointer[Float32, MutAnyOrigin],
               w: Pointer[Float32, MutAnyOrigin],
               b: Pointer[Float32, MutAnyOrigin],
               h: Pointer[Float32, MutAnyOrigin],
               o: Pointer[Float32, MutAnyOrigin],
               batch: Int32, din: Int32, dout: Int32, rank: Int32,
               scale: Float32):
    var m = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var d = Int(block_idx.y)
    if m < Int(batch) and d < Int(dout):
        var acc: Float64 = 0.0
        var k: Int = 0
        while k < Int(din):
            acc += Float64(x.unsafe_offset(m * Int(din) + k)[]) * Float64(
                w.unsafe_offset(d * Int(din) + k)[])
            k += 1
        var lacc: Float64 = 0.0
        var r: Int = 0
        while r < Int(rank):
            lacc += Float64(h.unsafe_offset(m * Int(rank) + r)[]) * Float64(
                b.unsafe_offset(d * Int(rank) + r)[])
            r += 1
        o.unsafe_offset(m * Int(dout) + d)[] = Float32(
            acc + Float64(scale) * lacc)


def run_case[batch: Int, din: Int, dout: Int, rank: Int](
        ctx: DeviceContext, seed: UInt64, scale: Float64) raises -> Bool:
    comptime nx = batch * din
    comptime nw = dout * din
    comptime na = rank * din
    comptime nb = dout * rank
    var hx = ctx.enqueue_create_host_buffer[DType.float32](nx)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](nw)
    var ha = ctx.enqueue_create_host_buffer[DType.float32](na)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](nb)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](batch * dout)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(nx):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    for i in range(nw):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hw[i] = Float32((rng_state >> 33) % 200) / 1000.0 - 0.1
    for i in range(na):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 200) / 1000.0 - 0.1
    for i in range(nb):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hb[i] = Float32((rng_state >> 33) % 200) / 1000.0 - 0.1
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](batch * dout)
    ctx.synchronize()
    for m in range(batch):
        for d in range(dout):
            var acc: Float64 = 0.0
            for k in range(din):
                acc += Float64(hx[m * din + k]) * Float64(hw[d * din + k])
            var lacc: Float64 = 0.0
            for r in range(rank):
                var h: Float64 = 0.0
                for k in range(din):
                    h += Float64(hx[m * din + k]) * Float64(ha[r * din + k])
                lacc += h * Float64(hb[d * rank + r])
            href[m * dout + d] = acc + scale * lacc
    var dx = ctx.enqueue_create_buffer[DType.float32](nx)
    var dw = ctx.enqueue_create_buffer[DType.float32](nw)
    var da = ctx.enqueue_create_buffer[DType.float32](na)
    var db = ctx.enqueue_create_buffer[DType.float32](nb)
    var do_ = ctx.enqueue_create_buffer[DType.float32](batch * dout)
    var dh = ctx.enqueue_create_buffer[DType.float32](batch * rank)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.synchronize()
    ctx.enqueue_function[hidden_kernel](dx, da, dh, Int32(batch),
        Int32(din), Int32(rank), grid_dim=(batch, rank), block_dim=1)
    ctx.enqueue_function[out_kernel](dx, dw, db, dh, do_, Int32(batch),
        Int32(din), Int32(dout), Int32(rank), Float32(scale),
        grid_dim=(batch, dout), block_dim=1)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(batch * dout):
        var got = Float64(ho[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case ", batch, "x", din, "x", dout, " r", rank,
          " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 4, 4, 1](ctx, 0x1111111, 0.5):
        print("FAILED")
        return
    if not run_case[2, 8, 8, 2](ctx, 0x2222222, 0.5):
        print("FAILED")
        return
    if not run_case[4, 16, 16, 1](ctx, 0x3333333, 0.5):
        print("FAILED")
        return
    if not run_case[16, 64, 64, 8](ctx, 0x4444444, 0.5):
        print("FAILED")
        return
    if not run_case[32, 128, 64, 16](ctx, 0x5555555, 0.5):
        print("FAILED")
        return
    print("lora-linear mojo: all ok")
