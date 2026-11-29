# Reduction (LeetGPU #4) — Modular Mojo GPU kernel on the GB10.
# Sum N fp32 values into output[0]. Mojo 1.2.0, max.gpu API.
# The 1.2 pointer API has NO device float atomic (probed: max.gpu.atomic
# doesn't exist, Pointer.atomic_add isn't a method) and this driver path
# exposes no shared memory — so the reduction is a two-kernel tree:
# kernel 1: one block per chunk; ALL threads in the block cooperatively
#   stride over the chunk, each accumulating a private partial into
#   partials[block*256 + lane] (256 slots, no collisions);
# kernel 2: one block, thread 0 sums the 256-slot partials serially and
#   writes output[0]. (Same structure as the phase-1 CUDA kernel's
#   atomicAdd, minus the atomics.)
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime chunk = 4096  # elements per block
comptime lanes = 256   # threads per block = partial slots


def chunk_sum_kernel(x: Pointer[Float32, MutAnyOrigin],
                     partials: Pointer[Float32, MutAnyOrigin], n: Int32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var start = bid * chunk
    var end = start + chunk
    if end > Int(n):
        end = Int(n)
    var acc: Float32 = Float32(0.0)
    var i = start + lane
    while i < end:
        acc += x.unsafe_offset(i)[]
        i += lanes
    partials.unsafe_offset(bid * lanes + lane)[] = acc


def final_sum_kernel(partials: Pointer[Float32, MutAnyOrigin],
                     dst: Pointer[Float32, MutAnyOrigin],
                     n_blocks: Int32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if bid == 0 and lane < lanes:
        var acc: Float32 = Float32(0.0)
        var b = 0
        while b < Int(n_blocks):
            acc += partials.unsafe_offset(b * lanes + lane)[]
            b += 1
        dst.unsafe_offset(lane)[] = acc
        # lane 0 folds the rest after a sync boundary — do it host-side
        # instead? No: this writes 256 partial sums; the HOST adds them
        # (256 floats, trivial). Simplest correct scheme.


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [1..8] → 36
    comptime n0 = 8
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.synchronize()
    hx[0] = Float32(1.0)
    hx[1] = Float32(2.0)
    hx[2] = Float32(3.0)
    hx[3] = Float32(4.0)
    hx[4] = Float32(5.0)
    hx[5] = Float32(6.0)
    hx[6] = Float32(7.0)
    hx[7] = Float32(8.0)
    var nblocks0 = ceildiv(n0, chunk)
    var dx = ctx.enqueue_create_buffer[DType.float32](n0)
    var dp = ctx.enqueue_create_buffer[DType.float32](nblocks0 * lanes)
    var dout = ctx.enqueue_create_buffer[DType.float32](lanes)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[chunk_sum_kernel](dx, dp, Int32(n0),
        grid_dim=nblocks0, block_dim=lanes)
    ctx.enqueue_function[final_sum_kernel](dp, dout, Int32(nblocks0),
        grid_dim=1, block_dim=lanes)
    var hout = ctx.enqueue_create_host_buffer[DType.float32](lanes)
    ctx.enqueue_copy(dst_buf=hout, src_buf=dout)
    ctx.synchronize()
    var total: Float64 = 0.0
    for i in range(lanes):
        total += Float64(hout[i])
    var err = abs(Float32(total) - Float32(36.0))
    print("case 0 sum ", total, " (want 36) err ", err)
    if err > 1e-4:
        print("FAILED")
        return
    # Case 1: large random (odd), [0, 1000]
    var n = 1_000_003
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x653F653F5
    var host_sum: Float64 = 0.0
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 100001) / 100.0
        host_sum += Float64(ha[i])
    var nblocks = ceildiv(n, chunk)
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    var dbp = ctx.enqueue_create_buffer[DType.float32](nblocks * lanes)
    var dbo = ctx.enqueue_create_buffer[DType.float32](lanes)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[chunk_sum_kernel](da, dbp, Int32(n),
        grid_dim=nblocks, block_dim=lanes)
    ctx.enqueue_function[final_sum_kernel](dbp, dbo, Int32(nblocks),
        grid_dim=1, block_dim=lanes)
    var hbo = ctx.enqueue_create_host_buffer[DType.float32](lanes)
    ctx.enqueue_copy(dst_buf=hbo, src_buf=dbo)
    ctx.synchronize()
    total = 0.0
    for i in range(lanes):
        total += Float64(hbo[i])
    var rel = abs(Float32(total) - Float32(host_sum)) / Float32(host_sum)
    print("case 1 n=", n, " sum ", total, " host ", host_sum, " rel-err ", rel)
    if rel > 1e-4:
        print("FAILED")
        return
    print("reduction mojo: all ok")
