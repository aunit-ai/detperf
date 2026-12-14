#include <cstdint>
#include <iostream>
#include <vector>

// Reference implementation: branchy threshold filter-and-sum.
// Causes frequent branch mispredictions on unpredictable signed inputs.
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

    int64_t total = 0;
    for (int rep = 0; rep < 2000; ++rep) {
        for (int i = 0; i < n; ++i) {
            int64_t v = data[i];
            if (v > 0) {
                total += v;
            }
        }
    }
    std::cout << total << "\n";
    return 0;
}
