# Rainbow table (LeetGPU #24) — Modular Mojo GPU kernel on the GB10.
# FNV-1a hash (4 byte-lane rounds, 32-bit truncated) applied R times to
# each int32 element; output the final 32-bit pattern as uint32.
# Mojo 1.2.0, max.gpu API. All device arithmetic in UInt32 (mod 2^32 is
# native wraparound); inputs are Int32 kernels args reinterpreted per
# element via bitcast.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256
comptime FNV_PRIME: UInt32 = 16777619
comptime OFFSET_BASIS: UInt32 = 2166136261


def fnv_u32_kernel(inp: Pointer[UInt32, MutAnyOrigin],
                   dst: Pointer[UInt32, MutAnyOrigin], n: Int32, r: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(n):
        var cur = inp.unsafe_offset(tid)[]
        var rounds = r
        while rounds > 0:
            var h = OFFSET_BASIS
            var byte_pos = 0
            while byte_pos < 4:
                var sh = UInt32(byte_pos * 8)
                var byte = (cur >> sh) & 0xFF
                h = (h ^ byte) * FNV_PRIME
                byte_pos += 1
            cur = h
            rounds -= 1
        dst.unsafe_offset(tid)[] = cur


def main() raises:
    var ctx = DeviceContext()
    # host buffers of UInt32 hold the int32 bit patterns directly
    # Case 0: statement example [123, 456, 789], R=2
    comptime n0 = 3
    var ha0 = ctx.enqueue_create_host_buffer[DType.uint32](n0)
    ctx.synchronize()
    ha0[0] = UInt32(123)
    ha0[1] = UInt32(456)
    ha0[2] = UInt32(789)
    var da0 = ctx.enqueue_create_buffer[DType.uint32](n0)
    var dd0 = ctx.enqueue_create_buffer[DType.uint32](n0)
    ctx.enqueue_copy(dst_buf=da0, src_buf=ha0)
    ctx.enqueue_function[fnv_u32_kernel](da0, dd0, Int32(n0), Int32(2),
        grid_dim=ceildiv(n0, block_size), block_dim=block_size)
    var hd0 = ctx.enqueue_create_host_buffer[DType.uint32](n0)
    ctx.enqueue_copy(dst_buf=hd0, src_buf=dd0)
    ctx.synchronize()
    # host reference for [123,456,789] R=2: run the same host loop
    var worst = 0
    var hseeds = ctx.enqueue_create_host_buffer[DType.uint32](n0)
    ctx.synchronize()
    hseeds[0] = UInt32(123)
    hseeds[1] = UInt32(456)
    hseeds[2] = UInt32(789)
    for i in range(n0):
        var want = fnv_host(hseeds[i], 2)
        if hd0[i] != want:
            worst += 1
    print("case 0 n=", n0, " mismatches ", worst)
    if worst > 0:
        print("FAILED")
        return
    # Case 1: large random, R=10
    var n = 1_000_003
    var ha = ctx.enqueue_create_host_buffer[DType.uint32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x853853853
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = UInt32((rng_state >> 33) % 2147483648)
    var da = ctx.enqueue_create_buffer[DType.uint32](n)
    var dd = ctx.enqueue_create_buffer[DType.uint32](n)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[fnv_u32_kernel](da, dd, Int32(n), Int32(10),
        grid_dim=ceildiv(n, block_size), block_dim=block_size)
    var hd = ctx.enqueue_create_host_buffer[DType.uint32](n)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
    ctx.synchronize()
    worst = 0
    for i in range(n):
        var cur = ha[i]
        var rounds = 10
        while rounds > 0:
            var h: UInt32 = 2166136261
            var byte_pos = 0
            while byte_pos < 4:
                var sh = UInt32(byte_pos * 8)
                var byte = (cur >> sh) & 0xFF
                h = (h ^ byte) * 16777619
                byte_pos += 1
            cur = h
            rounds -= 1
        if hd[i] != cur:
            worst += 1
    print("case 1 n=", n, " mismatches ", worst)
    if worst > 0:
        print("FAILED")
        return
    print("rainbow-table mojo: all ok")


def fnv_host(seed: UInt32, rounds: Int32) -> UInt32:
    var cur = seed
    var r = rounds
    while r > 0:
        var h: UInt32 = 2166136261
        var byte_pos = 0
        while byte_pos < 4:
            var sh = UInt32(byte_pos * 8)
            var byte = (cur >> sh) & 0xFF
            h = (h ^ byte) * 16777619
            byte_pos += 1
        cur = h
        r -= 1
    return cur
