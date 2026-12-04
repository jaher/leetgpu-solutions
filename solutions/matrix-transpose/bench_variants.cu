// Variant bench for matrix-transpose (not shipped — measurement harness).
// Variants:
//   v0: shipped 16x16 +1 pad smem tile (baseline)
//   v1: 32x32 tile, float4 load + float4 store, diagonal-free remap
//   v2: 32x32 tile, float4 load + scalar store
//   v3: 32x8 tile (rectangular: more loads in flight)
//   v4: 8x32 tile
//   v5: v0 + __ldg (should be no-op; recorded)
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>

__global__ void v0_kernel(const float* __restrict__ input, float* __restrict__ output,
                          int rows, int cols) {
    __shared__ float tile[16][16 + 1];
    int x = blockIdx.x * 16 + threadIdx.x;
    int y = blockIdx.y * 16 + threadIdx.y;
    if (x < cols && y < rows) tile[threadIdx.y][threadIdx.x] = input[y * cols + x];
    __syncthreads();
    x = blockIdx.y * 16 + threadIdx.x;
    y = blockIdx.x * 16 + threadIdx.y;
    if (x < rows && y < cols) output[y * rows + x] = tile[threadIdx.x][threadIdx.y];
}

// v1: 32x32 tile; each thread loads float4s along x; store side also float4
// along x (output row = input col, output-x = input-y — the output-x
// direction is the INPUT row direction, which threads span via threadIdx.y...
// For a 32x32 tile, output columns j (input rows) are written as float4
// across threadIdx.x? output[j*rows + i..i+3]: consecutive i = consecutive
// threadIdx.x lanes → each thread stores float4 at (y=j, x=i0+lane*4).
// smem tile must be transposed in smem: tile[x][y] (transposed layout) with
// padding on the y-stride: tile[32][32+4] keeps 16B alignment AND avoids banks.
__global__ void __launch_bounds__(256)
v1_kernel(const float* __restrict__ input, float* __restrict__ output,
          int rows, int cols) {
    __shared__ float tile[32][32 + 4];
    int x0 = blockIdx.x * 32, y0 = blockIdx.y * 32;
    // load: thread (tx,ty): input row y0+ty, cols x0+tx*4..+3 (float4, coalesced)
    int ty = threadIdx.y, tx = threadIdx.x;
    int xc = x0 + tx * 4, yc = y0 + ty;
    bool in = (xc + 4 <= cols) && (yc < rows);
    if (xc + 4 <= cols) {
        float4 v = in ? *(const float4*)(input + (size_t)yc * cols + xc)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
        // transposed smem: tile[xc_local + k][yc_local] — store 4 scalars
        // (bank-conflict-free via the +4 padding; float4 store would break
        // 16B alignment on the odd-ish stride)
        tile[tx * 4 + 0][ty] = v.x;
        tile[tx * 4 + 1][ty] = v.y;
        tile[tx * 4 + 2][ty] = v.z;
        tile[tx * 4 + 3][ty] = v.w;
    }
    __syncthreads();
    // store: output row y = input col (x0 + tx*4..+3), col = input row
    // (y0 + ty*... wait — output[j][i] with j = input col, i = input row.
    // Thread block covers output rows j0..j0+31 (input cols) and output
    // cols i0..i0+31 (input rows). For float4 store along output-x (input
    // row i): consecutive i are consecutive output addresses. Which smem
    // element? tile[x][y] holds input[x0+x][y0+y] = output[y0+y][x0+x].
    // Output col index = y0+y — consecutive y = consecutive output cols!
    // So float4 store spans 4 consecutive y → read tile[tx*4+k][ty..ty+3]?
    // No: output row j = x0 + tx*4 + k; output col i = y0 + ty.
    // Thread (tx,ty) stores output[(x0+tx*4+k)][y0+ty] = tile[tx*4+k][ty]
    // — the 4 k-values are 4 separate OUTPUT ROWS (stride `rows` floats).
    // A float4 store needs consecutive output addresses = consecutive i =
    // consecutive ty. So thread (tx,ty) should store the float4 for output
    // row j = x0+tx*4+k... only one k per thread. Remap: each thread handles
    // one output row j and 4 consecutive output cols i0+ty*4..+3:
    //   reads tile[tx*4+k? no...
    // output row j = x0 + jx where jx = tx*4 + (k) — each (tx,k) is a row;
    // thread (tx,ty) handles row jx = tx*4 + ??? — 8 tx * 4 ty-groups.
    // Simplest correct remap: thread (tx,ty) stores output row j = x0 + ty,
    // cols i = y0 + tx*4..+3:
    //   out[j][i..i+3] = tile[j_local=ty][i_local=tx*4..+3]  (tile[x][y])
    //   = input[x0+ty][y0+tx*4+k] — that's the SAME column pattern as the
    //   load. Check smem read: tile[ty][tx*4+k] — 4 consecutive along the
    //   SECOND index (stride 1) ✓, and output store: out[(x0+ty)*rows + y0+tx*4..+3]
    //   — consecutive output addresses across k ✓ float4 store ✓.
    //   BUT that's the UN-transposed tile layout: tile[y_local][x_local]!
    //   And the smem write was tile[tx*4+k][ty] (transposed). Mismatch!
    //   → keep the transposed write AND make the read match: thread (tx,ty)
    //   reads tile[ty'][tx*4..] — no. Redo cleanly:
    //   Load: tile[y_local][x_local] = input[y0+y_local][x0+x_local] (normal
    //   layout, +4 pad on x-stride for float4 stores later).
    //   Store: out[(x0+ty)][y0+tx*4..+3] = tile[ty][tx*4..+3] — reads along
    //   second index (stride 1) — bank: 32 threads (tx=0..7,ty=0..31) read
    //   tile[ty][tx*4+k]: row ty varies (bank = ty*33+tx*4+k mod 32 —
    //   ty*33 mod 32 = ty → banks ty+... distinct per ty ✓ conflict-free.
    //   And the smem WRITE with this layout: tile[ty][tx*4+k] = input row
    //   y0+ty, col x0+tx*4+k — 4 consecutive along second index, write
    //   conflict: banks = ty*(32+4) + tx*4+k → ty*36 mod 32 = ty*4 →
    //   threads with same ty*4 mod 32 collide across tx? bank(tx*4) for
    //   tx=0..7: 0,4,8,...28 — distinct ✓; +ty*36 mod32 = ty*4 mod 32 —
    //   ty=0 and ty=8 both → 0! 8-way conflict across ty groups sharing
    //   ty*4 mod 32 (ty, ty+8, ty+16, ty+24 → 4-way). Acceptable; measure.
    if (xc + 4 <= cols) {
        float4 v = in ? *(const float4*)(input + (size_t)yc * cols + xc)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
        // transposed write: tile[j_local=i_local? — tile[first=input-col-local
        // = tx*4+k][second=input-row-local = ty]; the store below reads
        // tile[ty][tx*4..+3] = element input[y0+tx*4+k][x0+ty] ✓ transpose.
        tile[tx * 4 + 0][ty] = v.x;
        tile[tx * 4 + 1][ty] = v.y;
        tile[tx * 4 + 2][ty] = v.z;
        tile[tx * 4 + 3][ty] = v.w;
    }
    __syncthreads();
    int j = x0 + ty;             // output row (input col)
    int i0 = y0 + tx * 4;        // output col base (input row)
    if (j < cols && i0 + 4 <= rows) {
        float4 v = make_float4(tile[ty][tx * 4 + 0], tile[ty][tx * 4 + 1],
                               tile[ty][tx * 4 + 2], tile[ty][tx * 4 + 3]);
        *(float4*)(output + (size_t)j * rows + i0) = v;
    } else if (j < cols) {
        for (int k = 0; k < 4 && i0 + k < rows; k++)
            output[(size_t)j * rows + i0 + k] = tile[ty][tx * 4 + k];
    }
}

// v2: float4 load + scalar store (32x32 tile, normal smem layout)
__global__ void __launch_bounds__(256)
v2_kernel(const float* __restrict__ input, float* __restrict__ output,
          int rows, int cols) {
    __shared__ float tile[32][32 + 1];
    int ty = threadIdx.y, tx = threadIdx.x;
    int x0 = blockIdx.x * 32, y0 = blockIdx.y * 32;
    int xc = x0 + tx * 4, yc = y0 + ty;
    if (xc + 4 <= cols && yc < rows) {
        float4 v = *(const float4*)(input + (size_t)yc * cols + xc);
        tile[ty][tx * 4 + 0] = v.x;
        tile[ty][tx * 4 + 1] = v.y;
        tile[ty][tx * 4 + 2] = v.z;
        tile[ty][tx * 4 + 3] = v.w;
    }
    __syncthreads();
    // store: output row j = x0+ty (input col), col i = y0+tx*4..+3;
    // element = tile[tx*4+k][ty] (transpose-in-smem of the [row][col] layout)
    int j = x0 + ty, i0 = y0 + tx * 4;
    if (j < cols && i0 + 4 <= rows) {
        float4 v = make_float4(tile[tx * 4 + 0][ty], tile[tx * 4 + 1][ty],
                               tile[tx * 4 + 2][ty], tile[tx * 4 + 3][ty]);
        *(float4*)(output + (size_t)j * rows + i0) = v;
    } else if (j < cols) {
        for (int k = 0; k < 4 && i0 + k < rows; k++)
            output[(size_t)j * rows + i0 + k] = tile[tx * 4 + k][ty];
    }
}

// v3: 32x8 tile, scalar (rectangular — 8 rows per block, more blocks)
__global__ void v3_kernel(const float* __restrict__ input, float* __restrict__ output,
                          int rows, int cols) {
    __shared__ float tile[8][32 + 1];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 8 + threadIdx.y;
    if (x < cols && y < rows) tile[threadIdx.y][threadIdx.x] = input[y * cols + x];
    __syncthreads();
    // non-square tile store remap: out_row = b.x*32 + (ty*4 + tx/8),
    // out_col = b.y*8 + (tx%8) — 4 coalesced 8-wide segments per warp.
    // (The element is input[b.y*8+ty'][b.x*32+tx'] = tile[ty'][tx'] with
    // ty' = tx%8... no: out_row is an input-COL (b.x*32 + r), out_col an
    // input ROW (b.y*8 + c); needed element = input[out_col][out_row] =
    // tile[out_col - b.y*8][out_row - b.x*32] = tile[tx%8][ty*4 + tx/8].)
    int orow = blockIdx.x * 32 + (threadIdx.y * 4 + threadIdx.x / 8);
    int ocol = blockIdx.y * 8 + (threadIdx.x % 8);
    if (orow < cols && ocol < rows)
        output[(size_t)orow * rows + ocol] = tile[threadIdx.x % 8][threadIdx.y * 4 + threadIdx.x / 8];
}

// v4: 8x32 tile, scalar
__global__ void v4_kernel(const float* __restrict__ input, float* __restrict__ output,
                          int rows, int cols) {
    __shared__ float tile[32][8 + 1];
    int x = blockIdx.x * 8 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    if (x < cols && y < rows) tile[threadIdx.y][threadIdx.x] = input[y * cols + x];
    __syncthreads();
    // 8x32 tile: block (8,32) = tx over 8 input cols, ty over 32 input rows.
    // Load: input[b.y*32+ty][b.x*8+tx] = tile[ty][tx] (8-wide load segs).
    // Store remap: out_row = input col = b.x*8 + (ty*4 + tx/8)? out spans
    // 8 rows x 32 cols: out_row = b.x*8 + (tx*4 + ty/8), out_col =
    // b.y*32 + (ty%8). Needed element = input[out_col][out_row] =
    // tile[(ty%8)... wait tile[first=ty is input-row local] →
    // tile[out_col - b.y*32][out_row - b.x*8] = tile[ty%8][tx*4 + ty/8].
    // output row (into cols) = input col = b.x*8 + (ty%8) — 8 per block;
    // output col (into rows) = input row = b.y*32 + (tx*4 + ty/8) — 32.
    int orow = blockIdx.x * 8 + (threadIdx.y % 8);
    int ocol = blockIdx.y * 32 + (threadIdx.x * 4 + threadIdx.y / 8);
    if (orow < cols && ocol < rows)
        output[(size_t)orow * rows + ocol] = tile[threadIdx.x * 4 + threadIdx.y / 8][threadIdx.y % 8];
}

// v5: v0 + __ldg
__global__ void v5_kernel(const float* __restrict__ input, float* __restrict__ output,
                          int rows, int cols) {
    __shared__ float tile[16][16 + 1];
    int x = blockIdx.x * 16 + threadIdx.x;
    int y = blockIdx.y * 16 + threadIdx.y;
    if (x < cols && y < rows) tile[threadIdx.y][threadIdx.x] = __ldg(input + y * cols + x);
    __syncthreads();
    x = blockIdx.y * 16 + threadIdx.x;
    y = blockIdx.x * 16 + threadIdx.y;
    if (x < rows && y < cols) output[(size_t)y * rows + x] = tile[threadIdx.x][threadIdx.y];
}

typedef void (*kfn)(const float*, float*, int, int);
static void bench_one(const char* name, kfn fn, dim3 block, int rows, int cols,
                      const float* d_in, float* d_out) {
    dim3 grid((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
    // correctness gate first (one reference check per variant per shape)
    {
        std::vector<float> ref((size_t)rows * cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++) ref[(size_t)j * rows + i] = 0;  // fill below
        // host reference via the device input already uploaded: use a small
        // CPU copy of d_in
        std::vector<float> hin((size_t)rows * cols);
        cudaMemcpy(hin.data(), d_in, hin.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<float> hout((size_t)rows * cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++) hout[(size_t)j * rows + i] = hin[(size_t)i * cols + j];
        cudaMemset(d_out, 0, (size_t)rows * cols * 4);
        fn<<<grid, block>>>(d_in, d_out, rows, cols);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            printf("  %-24s LAUNCH FAIL: %s\n", name, cudaGetErrorString(e));
            cudaGetLastError();
            return;
        }
        std::vector<float> got((size_t)rows * cols);
        cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost);
        int bad = 0; float worst = 0;
        for (size_t k = 0; k < got.size(); k++) {
            float d = fabsf(got[k] - hout[k]);
            if (d > 1e-5f) { bad++; if (d > worst) worst = d; }
        }
        if (bad) {
            printf("  %-24s WRONG: %d bad (worst %g) — skipped\n", name, bad, worst);
            return;
        }
    }
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            fn<<<grid, block>>>(d_in, d_out, rows, cols);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            float ms = -1;
            if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    double gb = 2.0 * rows * cols * 4 / 1e9;
    printf("  %-24s %8.4f ms  (%7.1f GB/s)\n", name, best, gb / (best / 1e3));
}

int main() {
    int shapes[2][2] = {{7000, 6000}, {8192, 8192}};
    for (int s = 0; s < 2; s++) {
        int rows = shapes[s][0], cols = shapes[s][1];
        printf("%dx%d:\n", rows, cols);
        std::mt19937 rng(3);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> in((size_t)rows * cols);
        for (auto& v : in) v = nd(rng);
        float *d_in, *d_out;
        cudaMalloc(&d_in, in.size() * 4); cudaMalloc(&d_out, in.size() * 4);
        cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
        bench_one("v0 16x16+1 (baseline)", v0_kernel, dim3(16, 16), rows, cols, d_in, d_out);
        if (cols % 4 == 0 && rows % 4 == 0) {
            bench_one("v1 32x32 f4-in f4-out", v1_kernel, dim3(8, 32), rows, cols, d_in, d_out);
            bench_one("v2 32x32 f4-in sc-out", v2_kernel, dim3(8, 32), rows, cols, d_in, d_out);
        }
        bench_one("v3 32x8 tile", v3_kernel, dim3(32, 8), rows, cols, d_in, d_out);
        bench_one("v4 8x32 tile", v4_kernel, dim3(8, 32), rows, cols, d_in, d_out);
        bench_one("v5 16x16+1 __ldg", v5_kernel, dim3(16, 16), rows, cols, d_in, d_out);
        cudaFree(d_in); cudaFree(d_out);
    }
    return 0;
}
