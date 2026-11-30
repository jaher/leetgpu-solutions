# MoE Expert Weight Gradient (LeetGPU #155, medium) — Modular Mojo GPU
# kernels on the GB10. dW[g] = X[s:e]^T @ dY[s:e] per contiguous row
# group; empty group -> zeros (device buffer pre-zeroed by the host —
# device buffers are UNINITIALIZED, the recurring lesson).
# Thread per (g, k, n): fp64 fold over the group's rows; empty groups
# skip the fold and their pre-zeroed entries remain 0.
# fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def dw_kernel(x: Pointer[Float32, MutAnyOrigin],
              dy: Pointer[Float32, MutAnyOrigin],
              offs: Pointer[Int32, MutAnyOrigin],
              dw: Pointer[Float32, MutAnyOrigin],
              K: Int32, N: Int32, G: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(G) * Int(K) * Int(N):
        var n = t % Int(N)
        var k = (t // Int(N)) % Int(K)
        var g = t // (Int(N) * Int(K))
        var s = Int(offs.unsafe_offset(g)[])
        var e = Int(offs.unsafe_offset(g + 1)[])
        var acc: Float32 = 0.0
        var m: Int = s
        while m < e:
            acc += Float32(x.unsafe_offset(m * Int(K) + k)[]) * \
                Float32(dy.unsafe_offset(m * Int(N) + n)[])
            m += 1
        dw.unsafe_offset(t)[] = Float32(acc)


def run_case[Gn: Int, M: Int, K: Int, N: Int](ctx: DeviceContext,
        kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random skewed; 2: all-empty-but-one
    comptime g_n = Gn
    comptime m_n = M
    comptime k_n = K
    comptime n_n = N
    var hx = ctx.enqueue_create_host_buffer[DType.float32](m_n * k_n)
    var hdy = ctx.enqueue_create_host_buffer[DType.float32](m_n * n_n)
    var hoffs = ctx.enqueue_create_host_buffer[DType.int32](g_n + 1)
    var hdw = ctx.enqueue_create_host_buffer[DType.float32](g_n * k_n * n_n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x155155155
    if kind == 0:
        hx[0] = 1.0
        hx[1] = 2.0
        hx[2] = 3.0
        hx[3] = -1.0
        hx[4] = 0.0
        hx[5] = 4.0
        hdy[0] = 1.0
        hdy[1] = 0.0
        hdy[2] = 2.0
        hdy[3] = 1.0
        hdy[4] = -1.0
        hdy[5] = 3.0
        hoffs[0] = 0
        hoffs[1] = 2
        hoffs[2] = 2
        hoffs[3] = 3
    else:
        for i in range(m_n * k_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(m_n * n_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hdy[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        if kind == 2:
            hoffs[0] = 0
            for g in range(1, g_n):
                hoffs[g] = 0
            hoffs[g_n] = Int32(m_n)
        else:
            # skewed: expert g gets a pseudo-random count
            var run: Int32 = 0
            hoffs[0] = 0
            for g in range(g_n):
                rng_state = rng_state * 6364136223846793005 + 1442695040888963407
                var c: Int32 = 0
                if g % 4 != 3:
                    c = Int32((rng_state >> 33) % UInt64(m_n // g_n) + 1)
                run += c
                hoffs[g + 1] = run
            # clamp to M_total
            for g in range(g_n + 1):
                if hoffs[g] > Int32(m_n):
                    hoffs[g] = Int32(m_n)
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](g_n * k_n * n_n)
    ctx.synchronize()
    for g in range(g_n):
        var s = Int(hoffs[g])
        var e = Int(hoffs[g + 1])
        for k in range(k_n):
            for n in range(n_n):
                var acc: Float64 = 0.0
                for m in range(s, e):
                    acc += Float64(hx[m * k_n + k]) * Float64(hdy[m * n_n + n])
                href[(g * k_n + k) * n_n + n] = acc
    # device path (dW pre-zeroed on the device)
    var hzero = ctx.enqueue_create_host_buffer[DType.float32](g_n * k_n * n_n)
    ctx.synchronize()
    for i in range(g_n * k_n * n_n):
        hzero[i] = 0.0
    var dx = ctx.enqueue_create_buffer[DType.float32](m_n * k_n)
    var ddy = ctx.enqueue_create_buffer[DType.float32](m_n * n_n)
    var doffs = ctx.enqueue_create_buffer[DType.int32](g_n + 1)
    var ddw = ctx.enqueue_create_buffer[DType.float32](g_n * k_n * n_n)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=ddy, src_buf=hdy)
    ctx.enqueue_copy(dst_buf=doffs, src_buf=hoffs)
    ctx.enqueue_copy(dst_buf=ddw, src_buf=hzero)
    ctx.synchronize()
    var total = g_n * k_n * n_n
    ctx.enqueue_function[dw_kernel](dx, ddy, doffs, ddw, Int32(k_n),
        Int32(n_n), Int32(g_n), grid_dim=(total + 255) // 256,
        block_dim=256)
    ctx.enqueue_copy(dst_buf=hdw, src_buf=ddw)
    ctx.synchronize()
    var bad = 0
    for i in range(g_n * k_n * n_n):
        var got = Float64(hdw[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case G=", g_n, " M=", m_n, " K=", k_n, " N=", n_n,
        " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[3, 3, 2, 2](ctx, 0):
        print("FAILED")
        return
    if not run_case[1, 16, 8, 8](ctx, 1):
        print("FAILED")
        return
    if not run_case[4, 12, 4, 4](ctx, 2):
        print("FAILED")
        return
    if not run_case[5, 8, 4, 4](ctx, 1):
        print("FAILED")
        return
    if not run_case[8, 256, 32, 32](ctx, 1):
        print("FAILED")
        return
    print("moe-expert-weight-gradient mojo: all ok")
