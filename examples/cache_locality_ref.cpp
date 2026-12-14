#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <vector>

// Reference implementation: column-major feature reduction over an N x 8 row-major matrix X.
// Computes y[c] = sum_{r=0..N-1} X[r][c] * w[r] for c in [0, 8), then outputs a 64-bit checksum.
// Reading one column at a time strides by 64 bytes per row; when N * 64 B exceeds L1/LL capacity,
// each column pass evicts prior cache lines, causing ~8x more L1 (D1) and last-level (LL) misses
// while executing nearly the exact same instruction count (Ir) as the row-major version.
int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    constexpr size_t COLS = 8;
    int64_t n_in = 0;
    if (!(std::cin >> n_in) || n_in <= 0) {
        return 0;
    }

    std::vector<int64_t> seeds;
    int64_t tok = 0;
    while (std::cin >> tok) {
        seeds.push_back(tok);
    }
    if (seeds.empty()) {
        seeds.push_back(1);
    }

    const size_t n = static_cast<size_t>(n_in);
    const size_t n_seeds = seeds.size();
    std::unique_ptr<int64_t[]> mat(new int64_t[n * COLS]);
    std::unique_ptr<uint64_t[]> weights(new uint64_t[n]);

    // Deterministic row-major initialization (identical in ref and opt)
    for (size_t r = 0; r < n; ++r) {
        const size_t base = r * COLS;
        const int64_t seed = seeds[r % n_seeds];
        weights[r] = static_cast<uint64_t>((seed * 3) + static_cast<int64_t>(r & 63U) + 1);
        for (size_t c = 0; c < COLS; ++c) {
            mat[base + c] = seed * static_cast<int64_t>(c + 1) - static_cast<int64_t>((r + c) & 31U);
        }
    }

    // Naive column-major traversal: strides across all N cache lines for every column
    uint64_t col_acc[COLS] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (size_t c = 0; c < COLS; ++c) {
        uint64_t acc = 0;
        for (size_t r = 0; r < n; ++r) {
            acc += static_cast<uint64_t>(mat[r * COLS + c]) * weights[r];
        }
        col_acc[c] = acc;
    }

    uint64_t checksum = 0;
    for (size_t c = 0; c < COLS; ++c) {
        checksum += col_acc[c] * static_cast<uint64_t>(c + 1);
    }
    std::cout << checksum << "\n";
    return 0;
}
