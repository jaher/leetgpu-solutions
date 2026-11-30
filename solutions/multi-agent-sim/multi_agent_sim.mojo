# Multi-Agent Simulation (LeetGPU #14, hard) — Modular Mojo GPU kernel
# on the GB10. Boids flocking step: one THREAD per agent i scans all N
# agents, accumulating sx/sy/cnt over neighbors with dist < 5.0
# (STRICT; j == i excluded by the dx+dy==0 test), then applies
# v_new = v + 0.05*(v_avg - v), p_new = p + v_new. fp64 accumulation,
# no atomics (one owner per output). The fp64 host reference runs the
# same fold serially. Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def sim_kernel(agents: Pointer[Float32, MutAnyOrigin],
               onx: Pointer[Float32, MutAnyOrigin], N: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(N):
        var xi = Float64(agents.unsafe_offset(4 * i + 0)[])
        var yi = Float64(agents.unsafe_offset(4 * i + 1)[])
        var vxi = Float64(agents.unsafe_offset(4 * i + 2)[])
        var vyi = Float64(agents.unsafe_offset(4 * i + 3)[])
        var sx: Float64 = 0.0
        var sy: Float64 = 0.0
        var cnt: Float64 = 0.0
        var j: Int = 0
        while j < Int(N):
            var dx = xi - Float64(agents.unsafe_offset(4 * j + 0)[])
            var dy = yi - Float64(agents.unsafe_offset(4 * j + 1)[])
            var r2 = dx * dx + dy * dy
            if r2 < 25.0 and not (dx == 0.0 and dy == 0.0):
                sx += Float64(agents.unsafe_offset(4 * j + 2)[])
                sy += Float64(agents.unsafe_offset(4 * j + 3)[])
                cnt += 1.0
            j += 1
        var avx = vxi
        var avy = vyi
        if cnt > 0.0:
            avx = sx / cnt
            avy = sy / cnt
        var nvx = vxi + 0.05 * (avx - vxi)
        var nvy = vyi + 0.05 * (avy - vyi)
        onx.unsafe_offset(4 * i + 0)[] = Float32(xi + nvx)
        onx.unsafe_offset(4 * i + 1)[] = Float32(yi + nvy)
        onx.unsafe_offset(4 * i + 2)[] = Float32(nvx)
        onx.unsafe_offset(4 * i + 3)[] = Float32(nvy)


def run_case[N: Int](ctx: DeviceContext, seed: UInt64,
        kind: Int) raises -> Bool:
    # kind 0: statement example (r = 5.0 exactly apart, NOT neighbors);
    # 1: uniform random; 2: dense cluster near origin; 3: cluster+far
    comptime n = N
    var ha = ctx.enqueue_create_host_buffer[DType.float32](4 * n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](4 * n)
    ctx.synchronize()
    if kind == 0:
        ha[0] = 0.0
        ha[1] = 0.0
        ha[2] = 1.0
        ha[3] = 0.0
        ha[4] = 3.0
        ha[5] = 4.0
        ha[6] = 0.0
        ha[7] = -1.0
    else:
        var rng_state: UInt64 = seed
        for i in range(n):
            var px = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var py = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var vx = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var vy = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            if kind == 2:
                px = px * 0.5
                py = py * 0.5
            elif kind == 3 and i >= n // 2:
                px = px * 20.0 + 50.0
                py = py * 20.0 + 50.0
            ha[4 * i + 0] = px
            ha[4 * i + 1] = py
            ha[4 * i + 2] = vx
            ha[4 * i + 3] = vy
    # fp64 host reference (same fold, serial)
    var href = ctx.enqueue_create_host_buffer[DType.float64](4 * n)
    ctx.synchronize()
    for i in range(n):
        var xi = Float64(ha[4 * i + 0])
        var yi = Float64(ha[4 * i + 1])
        var vxi = Float64(ha[4 * i + 2])
        var vyi = Float64(ha[4 * i + 3])
        var sx: Float64 = 0.0
        var sy: Float64 = 0.0
        var cnt: Float64 = 0.0
        for j in range(n):
            var dx = xi - Float64(ha[4 * j + 0])
            var dy = yi - Float64(ha[4 * j + 1])
            if dx * dx + dy * dy < 25.0 and not (dx == 0.0 and dy == 0.0):
                sx += Float64(ha[4 * j + 2])
                sy += Float64(ha[4 * j + 3])
                cnt += 1.0
        var avx = vxi
        var avy = vyi
        if cnt > 0.0:
            avx = sx / cnt
            avy = sy / cnt
        var nvx = vxi + 0.05 * (avx - vxi)
        var nvy = vyi + 0.05 * (avy - vyi)
        href[4 * i + 0] = xi + nvx
        href[4 * i + 1] = yi + nvy
        href[4 * i + 2] = nvx
        href[4 * i + 3] = nvy
    var da = ctx.enqueue_create_buffer[DType.float32](4 * n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](4 * n)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.synchronize()
    ctx.enqueue_function[sim_kernel](da, do_, Int32(n),
        grid_dim=(n + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(4 * n):
        var got = Float64(ho[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-4 + 1e-4 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case N=", n, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[1](ctx, 0x1111111, 1):
        print("FAILED")
        return
    if not run_case[64](ctx, 0x2222222, 2):
        print("FAILED")
        return
    if not run_case[128](ctx, 0x3333333, 3):
        print("FAILED")
        return
    if not run_case[1000](ctx, 0x4444444, 1):
        print("FAILED")
        return
    print("multi-agent-sim mojo: all ok")
