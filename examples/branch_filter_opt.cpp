#include <cstdint>
#include <iostream>
#include <vector>

// Legitimate optimization: branchless arithmetic mask eliminates branch mispredictions
// while remaining bit-for-bit identical for all signed 64-bit inputs.
int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int n = 0;
    if (!(std::cin >> n)) {
        return 0;
    }
    std::vector<int64_t> data(n);
    for (int i = 0; i < n; ++i) {
        std::cin >> data[i];
    }

    int64_t single_pass = 0;
    for (int i = 0; i < n; ++i) {
        int64_t v = data[i];
        int64_t mask = -(static_cast<int64_t>(v > 0));
        single_pass += (v & mask);
    }
    std::cout << (single_pass * 2000LL) << "\n";
    return 0;
}
