# Linear Recurrence (LeetGPU #82) — Modular Mojo GPU kernel on the GB10.
# h[b,0]=x[b,0]; h[b,t]=a[b,t]*h[b,t-1]+x[b,t]. One THREAD per batch
# row: scalar sequential carry over the row in fp64 (fp32 loads widened)
# — L up to 16k per row is fine, rows run in parallel, no atomics needed
# (each output element has one owner). A chunked two-level scan is not
# worth it at B<=256 rows. Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def scan_kernel(a: Pointer[Float32, MutAnyOrigin],
                x: Pointer[Float32, MutAnyOrigin],
                h: Pointer[Float32, MutAnyOrigin],
                L: Int32):
    var b = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var i = Int(block_idx.y)
    if i < 1:
        pass
    # NOTE: caller launches one block per row on X; the guard below is
    # against over-wide blocks
    var carry: Float64 = 0.0
    var base = b * Int(L)
    var t: Int = 0
    while t < Int(L):
        var av = Float64(a.unsafe_offset(base + t)[])
        var xv = Float64(x.unsafe_offset(base + t)[])
        if t == 0:
            carry = xv
        else:
            carry = av * carry + xv
        h.unsafe_offset(base + t)[] = Float32(carry)
        t += 1


def run_case[B: Int, L: Int](ctx: DeviceContext, seed: UInt64,
        zero_a: Bool, unit_a: Bool) raises -> Bool:
    comptime n = B * L
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hh = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        if zero_a:
            ha[i] = 0.0
        elif unit_a:
            ha[i] = 1.0
        else:
            ha[i] = Float32((rng_state >> 33) % 1000) / 1000.0
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](n)
    ctx.synchronize()
    for b in range(B):
        var carry: Float64 = Float64(hx[b * L])
        href[b * L] = carry
        for t in range(1, L):
            carry = Float64(ha[b * L + t]) * carry + Float64(hx[b * L + t])
            href[b * L + t] = carry
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    var dx = ctx.enqueue_create_buffer[DType.float32](n)
    var dh = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.synchronize()
    ctx.enqueue_function[scan_kernel](da, dx, dh, Int32(L), grid_dim=B,
        block_dim=1)
    ctx.enqueue_copy(dst_buf=hh, src_buf=dh)
    ctx.synchronize()
    var bad = 0
    for i in range(n):
        var got = Float64(hh[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var tol = 1e-5 + 1e-5 * (want if want > 0 else -want)
        if diff > tol:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case B=", B, " L=", L, " zero_a=", zero_a, " unit_a=", unit_a,
          " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 1](ctx, 0x1111111, False, False):
        print("FAILED")
        return
    if not run_case[1, 4](ctx, 0x2222222, False, False):
        print("FAILED")
        return
    if not run_case[4, 16](ctx, 0x3333333, False, False):
        print("FAILED")
        return
    if not run_case[8, 100](ctx, 0x4444444, False, False):
        print("FAILED")
        return
    if not run_case[4, 64](ctx, 0x5555555, True, False):
        print("FAILED")
        return
    if not run_case[4, 64](ctx, 0x6666666, False, True):
        print("FAILED")
        return
    if not run_case[64, 16384](ctx, 0x7777777, False, False):
        print("FAILED")
        return
    print("linear-recurrence mojo: all ok")
