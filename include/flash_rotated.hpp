#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace flash {

// One class in descending score order. The first five columns are
// cx, cy, width, height, angle. The caller supplies the exact rotated
// overlap predicate (including its threshold and equality convention).
// Intended for finite pixel coordinates and positive overlap thresholds.
using RotatedRow = std::array<float, 6>;

inline double enclosing_radius(const RotatedRow& b) {
    // Half a pixel of slack per box for the FP32 polygon calculation.
    return 0.5 * (std::sqrt(double(b[2])*b[2] + double(b[3])*b[3]) + 1.);
}

template<class Suppresses>
std::vector<int> rotated_presorted(const std::vector<RotatedRow>& rows,
                                   Suppresses suppresses) {
    if (rows.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Too many rotated boxes");
    constexpr int slots = 128;
    constexpr double width = 64.;
    int head[slots];
    std::fill_n(head, slots, -1);
    struct Entry { int id, next; double radius; };
    std::vector<Entry> live;
    std::vector<int> keep;
    keep.reserve(rows.size());
    live.reserve(rows.size());
    double largest = 0.;
    auto bin = [](double x) {
        return int(std::clamp(x / width, -1.e9, 1.e9));
    };
    for (int i = 0; i < int(rows.size()); ++i) {
        const auto& a = rows[i];
        const double r = enclosing_radius(a);
        // Intersecting rectangles have intersecting enclosing disks.
        // Only the maximum radius among *kept* boxes is needed.
        const int first = bin(a[0] - (r + largest));
        const int last = std::min(first + slots - 1, bin(a[0] + (r + largest)));
        bool reject = false;
        for (int k = first; k <= last && !reject; ++k) {
            for (int j = head[k & (slots - 1)]; j >= 0; j = live[j].next) {
                const auto& e = live[j];
                const auto& b = rows[e.id];
                const double dx = double(a[0]) - b[0], dy = double(a[1]) - b[1];
                const double d = r + e.radius;
                if (dx*dx + dy*dy <= d*d && suppresses(b, a)) {
                    reject = true;
                    break;
                }
            }
        }
        if (reject) continue;
        int& top = head[bin(a[0]) & (slots - 1)];
        live.push_back({i, top, r});
        top = int(live.size()) - 1;
        largest = std::max(r, largest);
        keep.push_back(i);
    }
    return keep;
}
}  // namespace flash
