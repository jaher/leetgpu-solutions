# Color inversion (LeetGPU #7) — Modular Mojo GPU kernel on the GB10.
# IN-PLACE: invert RGB (channels 0-2) of a uint8 RGBA image, keep alpha.
# Mojo 1.2.0, max.gpu API. UInt8 loads/stores via DType.uint8 buffers.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def invert_kernel(img: Pointer[UInt8, MutAnyOrigin], n: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(n):
        var p = 4 * tid
        img.unsafe_offset(p)[] = 255 - img.unsafe_offset(p)[]
        img.unsafe_offset(p + 1)[] = 255 - img.unsafe_offset(p + 1)[]
        img.unsafe_offset(p + 2)[] = 255 - img.unsafe_offset(p + 2)[]


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [255,0,128,255 | 0,255,0,255]
    comptime n0 = 2
    var hi = ctx.enqueue_create_host_buffer[DType.uint8](8)
    ctx.synchronize()
    hi[0] = UInt8(255)
    hi[1] = UInt8(0)
    hi[2] = UInt8(128)
    hi[3] = UInt8(255)
    hi[4] = UInt8(0)
    hi[5] = UInt8(255)
    hi[6] = UInt8(0)
    hi[7] = UInt8(255)
    var di = ctx.enqueue_create_buffer[DType.uint8](8)
    ctx.enqueue_copy(dst_buf=di, src_buf=hi)
    ctx.enqueue_function[invert_kernel](di, Int32(n0),
        grid_dim=ceildiv(n0, block_size), block_dim=block_size)
    var ho = ctx.enqueue_create_host_buffer[DType.uint8](8)
    ctx.enqueue_copy(dst_buf=ho, src_buf=di)
    ctx.synchronize()
    comptime want0 = (0, 255, 127, 255, 255, 0, 255, 255)
    var worst = 0
    comptime for i in range(8):
        if ho[i] != UInt8(want0[i]):
            worst += 1
    print("case 0 mismatches ", worst)
    if worst > 0:
        print("FAILED")
        return
    # Case 1: large random (odd count), full uint8 range
    var n = 1_000_003
    var total = 4 * n
    var ha = ctx.enqueue_create_host_buffer[DType.uint8](total)
    ctx.synchronize()
    var rng_state: UInt64 = 0x453D5453D
    for i in range(total):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = UInt8((rng_state >> 33) % 256)
    var da = ctx.enqueue_create_buffer[DType.uint8](total)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[invert_kernel](da, Int32(n),
        grid_dim=ceildiv(n, block_size), block_dim=block_size)
    var hb = ctx.enqueue_create_host_buffer[DType.uint8](total)
    ctx.enqueue_copy(dst_buf=hb, src_buf=da)
    ctx.synchronize()
    worst = 0
    for i in range(n):
        var p = 4 * i
        for c in range(3):
            if hb[p + c] != 255 - ha[p + c]:
                worst += 1
        if hb[p + 3] != ha[p + 3]:
            worst += 1
    print("case 1 n=", n, " mismatches ", worst)
    if worst > 0:
        print("FAILED")
        return
    print("color-inversion mojo: all ok")
