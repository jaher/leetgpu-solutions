# Monte Carlo integration (LeetGPU #35) — Modular Mojo GPU kernel on the
# GB10. result = (b-a) * mean(y_samples). Two-kernel partials scheme (no
# atomics on this driver path): per-block per-lane slots, host fold of the
# per-lane slots in fp64, scale by (b-a)/N. Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def lane_sums_kernel(x: Pointer[Float32, MutAnyOrigin],
                     part: Pointer[Float32, MutAnyOrigin],
                     n: Int32):
    # one block per chunk of block_size*block_size elements; each lane sums
    # block_size strided elements into its slot
    var pid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var acc: Float32 = Float32(0.0)
    var base = pid * block_size * block_size
    for i in range(block_size):
        var idx = base + i * block_size + lane
        if idx < Int(n):
            acc += x.unsafe_offset(idx)[]
    part.unsafe_offset(pid * block_size + lane)[] = acc


def run_case[n: Int](ctx: DeviceContext, a: Float64, b: Float64,
                     lo: Float64, hi: Float64, seed: UInt64) raises -> Bool:
    var hy = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hy[i] = Float32(lo + (Float64((rng_state >> 33) % 1000000) / 1e6)
                        * (hi - lo))
    comptime nb = ceildiv(n, block_size * block_size)
    var dy = ctx.enqueue_create_buffer[DType.float32](n)
    var dpart = ctx.enqueue_create_buffer[DType.float32](nb * block_size)
    ctx.enqueue_copy(dst_buf=dy, src_buf=hy)
    ctx.enqueue_function[lane_sums_kernel](dy, dpart, Int32(n),
        grid_dim=nb, block_dim=block_size)
    var hpart = ctx.enqueue_create_host_buffer[DType.float32](nb * block_size)
    ctx.enqueue_copy(dst_buf=hpart, src_buf=dpart)
    ctx.synchronize()
    # host fold in fp64
    var total: Float64 = 0.0
    for i in range(nb * block_size):
        total += Float64(hpart[i])
    var got = (b - a) * total / Float64(n)
    # fp64 reference over the samples
    var ref_acc: Float64 = 0.0
    for i in range(n):
        ref_acc += Float64(hy[i])
    var want = (b - a) * ref_acc / Float64(n)
    var awant = want
    if awant < 0.0:
        awant = -awant
    var tol = 0.01 + 0.01 * awant
    var err = got - want
    if err < 0.0: err = -err
    var ok = err <= tol
    if ok:
        print("case n=", n, " got ", got, " want ", want, " ok")
    else:
        print("case n=", n, " got ", got, " want ", want, " FAIL")
    return ok


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1](ctx, 0.0, 1.0, 0.0, 1.0, 0x1111111):
        print("FAILED")
        return
    if not run_case[4](ctx, -10.0, 10.0, -1.0, 1.0, 0x2222222):
        print("FAILED")
        return
    if not run_case[1000](ctx, 0.0, 2.0, -5.0, 5.0, 0x3333333):
        print("FAILED")
        return
    if not run_case[10_000_000](ctx, -10.0, 10.0, -1000.0, 1000.0, 0x4444444):
        print("FAILED")
        return
    print("monte-carlo-integration mojo: all ok")
