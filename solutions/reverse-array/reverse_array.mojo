# Reverse array (LeetGPU #19) — Modular Mojo GPU kernel on the GB10.
# In-place reversal of a float32 array (upstream marks input "inout").
# Mojo 1.2.0, max.gpu API. Kernel: threads in the first half swap their
# element with its mirror (each pair handled exactly once, no races).
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def reverse_kernel(p: Pointer[Float32, MutAnyOrigin], n: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var half = Int(n) // 2
    if tid < half:
        var mirror = Int(n) - 1 - tid
        var v = p.unsafe_offset(tid)[]
        var w = p.unsafe_offset(mirror)[]
        p.unsafe_offset(mirror)[] = v
        p.unsafe_offset(tid)[] = w
    # odd middle element: self-swap, correctly untouched


def main() raises:
    var ctx = DeviceContext()
    # correctness sweep: statement fixed cases + odd/even random tails
    var rng_state: UInt64 = 0x553553553
    for si in range(4):
        var n: Int
        if si == 0:
            n = 4
        elif si == 1:
            n = 1
        elif si == 2:
            n = 30
        else:
            n = 1_000_003  # odd, non-multiple of block
        var hp = ctx.enqueue_create_host_buffer[DType.float32](n)
        var hexpect = ctx.enqueue_create_host_buffer[DType.float32](n)
        ctx.synchronize()
        for i in range(n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hp[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
        for i in range(n):
            hexpect[i] = hp[n - 1 - i]
        var dp = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_copy(dst_buf=dp, src_buf=hp)
        ctx.enqueue_function[reverse_kernel](dp, Int32(n),
            grid_dim=ceildiv(ceildiv(n, 2), block_size), block_dim=block_size)
        ctx.enqueue_copy(dst_buf=hp, src_buf=dp)
        ctx.synchronize()
        var worst = Float32(0)
        for i in range(n):
            var err = hp[i] - hexpect[i]
            if err < 0: err = -err
            if err > worst: worst = err
        print("case ", si, " n=", n, " ok (worst ", worst, ")")
        if worst > 0:
            print("FAILED")
            return
    print("reverse-array mojo: all ok")
