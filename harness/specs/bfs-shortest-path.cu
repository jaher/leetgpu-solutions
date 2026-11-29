// Spec: BFS shortest path (hard)
// LeetGPU challenge 46: 4-direction BFS on a 0/1 grid; return steps or -1.
// Reference: CPU BFS (queue). Exact integer match required.
// Perf: 500x500.
// Signature: solve(grid, rows, cols, start_row, start_col, end_row, end_col) -> int
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <queue>

extern "C" int solve(const int* grid, int rows, int cols,
                     int start_row, int start_col,
                     int end_row, int end_col);

static int cpu_bfs(const std::vector<int>& grid, int rows, int cols,
                   int sr, int sc, int er, int ec) {
    if (sr == er && sc == ec) return 0;
    std::vector<int> dist((size_t)rows * cols, -1);
    std::queue<std::pair<int,int>> q;
    dist[(size_t)sr * cols + sc] = 0;
    q.push({sr, sc});
    const int dr[4] = {-1, 1, 0, 0}, dc[4] = {0, 0, -1, 1};
    while (!q.empty()) {
        auto [r, c] = q.front(); q.pop();
        for (int e = 0; e < 4; e++) {
            int nr = r + dr[e], nc = c + dc[e];
            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
            if (grid[(size_t)nr * cols + nc] != 0) continue;
            if (dist[(size_t)nr * cols + nc] != -1) continue;
            dist[(size_t)nr * cols + nc] = dist[(size_t)r * cols + c] + 1;
            if (nr == er && nc == ec) return dist[(size_t)nr * cols + nc];
            q.push({nr, nc});
        }
    }
    return -1;
}

static bool run_case(const std::vector<int>& grid, int rows, int cols,
                     int sr, int sc, int er, int ec, const char* tag) {
    int* d_grid = cuda_malloc_i((size_t)rows * cols);
    cuda_memcpy_h2d(d_grid, grid.data(), (size_t)rows * cols * 4);
    int got = solve((int*)d_grid, rows, cols, sr, sc, er, ec);
    cuda_sync();
    int want = cpu_bfs(grid, rows, cols, sr, sc, er, ec);
    bool ok = got == want;
    printf("%-14s %dx%d (%d,%d)->(%d,%d): %d want %d %s", tag, rows, cols,
           sr, sc, er, ec, got, want, ok ? "ok" : "FAIL");
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(46);

    // statement example 1: answer 6
    {
        std::vector<int> g = {
            0, 0, 0, 0,
            1, 1, 0, 1,
            0, 0, 0, 0,
            0, 1, 1, 0
        };
        if (!run_case(g, 4, 4, 0, 0, 3, 3, "example1")) return 1;
    }
    // statement example 2: -1
    {
        std::vector<int> g = {
            0, 1, 0,
            1, 1, 1,
            0, 0, 0
        };
        if (!run_case(g, 3, 3, 0, 0, 0, 2, "example2")) return 1;
    }
    // start == end
    {
        std::vector<int> g = {0, 1, 0};
        if (!run_case(g, 1, 3, 0, 0, 0, 0, "same-cell")) return 1;
    }
    // 1x1 grid
    {
        std::vector<int> g = {0};
        if (!run_case(g, 1, 1, 0, 0, 0, 0, "1x1")) return 1;
    }
    // single row corridor
    {
        int n = 64;
        std::vector<int> g(n, 0);
        if (!run_case(g, 1, n, 0, 0, 0, n - 1, "corridor")) return 1;
    }
    // fully blocked except a serpentine path
    {
        int rows = 7, cols = 7;
        std::vector<int> g((size_t)rows * cols, 1);
        // snake: row0 all free, col6 free down, row6... build a serpentine
        for (int c = 0; c < cols; c++) g[c] = 0;                    // row 0
        for (int r = 0; r < rows; r++) g[(size_t)r * cols + 6] = 0; // col 6
        for (int c = 0; c < cols; c++) g[(size_t)6 * cols + c] = 0; // row 6
        for (int r = 0; r < rows; r++) g[(size_t)r * cols + 0] = 0; // col 0
        if (!run_case(g, rows, cols, 0, 0, 6, 6, "serpentine")) return 1;
    }
    // random obstacle density 30%, multiple endpoints
    {
        int rows = 100, cols = 100;
        std::vector<int> g((size_t)rows * cols);
        for (auto& v : g) v = (rng() % 10 < 3) ? 1 : 0;
        g[0] = 0;
        g[(size_t)(rows-1) * cols + cols-1] = 0;
        if (!run_case(g, rows, cols, 0, 0, rows-1, cols-1, "rand-30pct")) return 1;
    }
    // unreachable: wall across the middle
    {
        int rows = 50, cols = 50;
        std::vector<int> g((size_t)rows * cols, 0);
        for (int c = 0; c < cols; c++) g[(size_t)25 * cols + c] = 1;
        if (!run_case(g, rows, cols, 0, 0, rows-1, cols-1, "walled")) return 1;
    }
    // moderate: 200x200 random
    {
        int rows = 200, cols = 200;
        std::vector<int> g((size_t)rows * cols);
        for (auto& v : g) v = (rng() % 10 < 4) ? 1 : 0;
        g[0] = 0;
        g[(size_t)(rows-1) * cols + cols-1] = 0;
        if (!run_case(g, rows, cols, 0, 0, rows-1, cols-1, "moderate")) return 1;
    }
    // perf shape 500x500 random 35%
    {
        int rows = 500, cols = 500;
        std::vector<int> g((size_t)rows * cols);
        for (auto& v : g) v = (rng() % 100 < 35) ? 1 : 0;
        g[0] = 0;
        g[(size_t)(rows-1) * cols + cols-1] = 0;
        if (!run_case(g, rows, cols, 0, 0, rows-1, cols-1, "perf-shape")) return 1;
    }
    // perf shape connected: 15% density (corners reliably connected at low density)
    {
        int rows = 500, cols = 500;
        std::vector<int> g((size_t)rows * cols);
        for (auto& v : g) v = (rng() % 100 < 15) ? 1 : 0;
        g[0] = 0;
        g[(size_t)(rows-1) * cols + cols-1] = 0;
        if (!run_case(g, rows, cols, 0, 0, rows-1, cols-1, "perf-15pct")) return 1;
    }
    printf("bfs-shortest-path: all ok\n");
    return 0;
}
