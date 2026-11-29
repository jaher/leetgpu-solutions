# Nearest neighbor (LeetGPU #38) — Modular Mojo GPU kernel on the GB10.
# indices[i] = argmin_{j != i} |p_i - p_j|^2, exact, ties -> lowest j.
# One thread per query point i scanning all j with strict < (first-seen
# wins = lowest index) — same structure as the phase-1 CUDA kernel.
# Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx


def nn_kernel(pts: Pointer[Float32, MutAnyOrigin],
              idx: Pointer[Int32, MutAnyOrigin], n: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        var xi = pts.unsafe_offset(3 * i)[]
        var yi = pts.unsafe_offset(3 * i + 1)[]
        var zi = pts.unsafe_offset(3 * i + 2)[]
        var best: Float32 = 1e30
        var best_j: Int32 = 0
        for j in range(Int(n)):
            if j != i:
                var dx = pts.unsafe_offset(3 * j)[] - xi
                var dy = pts.unsafe_offset(3 * j + 1)[] - yi
                var dz = pts.unsafe_offset(3 * j + 2)[] - zi
                var d = dx * dx + dy * dy + dz * dz
                if d < best:
                    best = d
                    best_j = Int32(j)
        idx.unsafe_offset(i)[] = best_j


def run_case[n: Int](ctx: DeviceContext, seed: UInt64) raises -> Bool:
    comptime n3 = n * 3
    var hp = ctx.enqueue_create_host_buffer[DType.float32](n3)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(n3):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hp[i] = Float32((rng_state >> 33) % 2000000) / 1000.0 - 1000.0
    var dp = ctx.enqueue_create_buffer[DType.float32](n3)
    var di = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_copy(dst_buf=dp, src_buf=hp)
    ctx.enqueue_function[nn_kernel](dp, di, Int32(n),
        grid_dim=ceildiv(n, 256), block_dim=256)
    var hi = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.enqueue_copy(dst_buf=hi, src_buf=di)
    ctx.synchronize()
    # host reference: same O(N^2) fp32 scan
    var bad = 0
    for i in range(n):
        var best: Float64 = 1e30
        var bj = 0
        for j in range(n):
            if j != i:
                var dx = Float64(hp[3 * i]) - Float64(hp[3 * j])
                var dy = Float64(hp[3 * i + 1]) - Float64(hp[3 * j + 1])
                var dz = Float64(hp[3 * i + 2]) - Float64(hp[3 * j + 2])
                var d = dx * dx + dy * dy + dz * dz
                if d < best:
                    best = d
                    bj = j
        if Int(hi[i]) != bj:
            bad += 1
            if bad <= 3:
                print("  i=", i, " got ", Int(hi[i]), " want ", bj)
    print("case n=", n, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[3](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[10](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[100](ctx, 0x4444444):
        print("FAILED")
        return
    if not run_case[1000](ctx, 0x5555555):
        print("FAILED")
        return
    print("nearest-neighbor mojo: all ok")
