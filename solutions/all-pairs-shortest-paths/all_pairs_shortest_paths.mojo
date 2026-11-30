# All-pairs shortest paths (LeetGPU #73, hard) — Modular Mojo GPU
# kernel on the GB10. Floyd-Warshall: one launch per k (sequential
# k loop), each launch a thread per cell doing
# d[i][j] = min(d[i][j], d[i][k] + d[k][j]). The intra-launch
# hazard is safe by FW construction (row/column k are unchanged
# during step k since d[k][k] = 0). IEEE inf carries the no-edge
# algebra. fp32 per-cell relaxation (fp32-chain tolerance class).
# Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def relax_kernel(d: Pointer[Float32, MutAnyOrigin], N: Int32,
                 k: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(N) * Int(N):
        var r = i // Int(N)
        var c = i % Int(N)
        var dik = d.unsafe_offset(r * Int(N) + Int(k))[]
        var dkj = d.unsafe_offset(Int(k) * Int(N) + c)[]
        var cand = dik + dkj
        var cur = d.unsafe_offset(i)[]
        if cand < cur:
            d.unsafe_offset(i)[] = cand


def run_case[N: Int](ctx: DeviceContext, seed: UInt64, kind: Int) raises -> Bool:
    # kind 0: statement example; 1: dense non-negative; 2: neg-DAG;
    # 3: sparse chain
    comptime n = N
    var hd = ctx.enqueue_create_host_buffer[DType.float32](n * n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](n * n)
    ctx.synchronize()
    var INF: Float32 = 1e30    # stand-in for +inf (no NaN algebra needed:
                               # min-plus with a big finite keeps order;
                               # the CUDA harness uses true inf — for the
                               # self-check the difference is invisible
                               # since no negative cycles exist and paths
                               # never exceed 1e30)
    if kind == 0:
        var vals = ctx.enqueue_create_host_buffer[DType.float32](16)
        ctx.synchronize()
        vals[0] = 0.0
        vals[1] = 5.0
        vals[2] = INF
        vals[3] = 10.0
        vals[4] = INF
        vals[5] = 0.0
        vals[6] = 3.0
        vals[7] = INF
        vals[8] = INF
        vals[9] = INF
        vals[10] = 0.0
        vals[11] = 1.0
        vals[12] = INF
        vals[13] = INF
        vals[14] = INF
        vals[15] = 0.0
        for i in range(n * n):
            hd[i] = vals[i]
    else:
        var rng_state: UInt64 = seed
        for i in range(n):
            for j in range(n):
                rng_state = rng_state * 6364136223846793005 + 1442695040888963407
                var r = Float32((rng_state >> 33) % 1000) / 100.0
                if kind == 1:
                    hd[i * n + j] = r
                elif kind == 2:
                    # upper-triangular DAG with weights [-5, 10]
                    if j > i and (rng_state >> 33) % 3 != 0:
                        hd[i * n + j] = r * 0.15 - 5.0
                    else:
                        hd[i * n + j] = INF
                else:
                    if j == i + 1 or (rng_state >> 33) % 4 == 0:
                        hd[i * n + j] = r * 0.035 + 0.5
                    else:
                        hd[i * n + j] = INF
        for i in range(n):
            hd[i * n + i] = 0.0
    # host reference: sequential FW in fp64 (same big-finite stand-in)
    var href = ctx.enqueue_create_host_buffer[DType.float64](n * n)
    ctx.synchronize()
    for i in range(n * n):
        href[i] = Float64(hd[i])
    for k in range(n):
        for i in range(n):
            var dik = href[i * n + k]
            if dik >= 1e29:
                continue
            for j in range(n):
                var cand = dik + href[k * n + j]
                if cand < href[i * n + j]:
                    href[i * n + j] = cand
    # device path
    var dd = ctx.enqueue_create_buffer[DType.float32](n * n)
    ctx.enqueue_copy(dst_buf=dd, src_buf=hd)
    ctx.synchronize()
    var k: Int = 0
    while k < n:
        ctx.enqueue_function[relax_kernel](dd, Int32(n), Int32(k),
            grid_dim=(n * n + 255) // 256, block_dim=256)
        k += 1
    ctx.enqueue_copy(dst_buf=ho, src_buf=dd)
    ctx.synchronize()
    var bad = 0
    for i in range(n * n):
        var got = Float64(ho[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-4 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case N=", n, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[4](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[1](ctx, 0, 1):
        print("FAILED")
        return
    if not run_case[64](ctx, 0x1111111, 2):
        print("FAILED")
        return
    if not run_case[64](ctx, 0x2222222, 1):
        print("FAILED")
        return
    if not run_case[128](ctx, 0x3333333, 3):
        print("FAILED")
        return
    if not run_case[256](ctx, 0x4444444, 1):
        print("FAILED")
        return
    print("all-pairs-shortest-paths mojo: all ok")
