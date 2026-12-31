#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace flash {

// RT-DETR Paddle counts inclusive pixels. SAHI 0.9.3 uses continuous
// coordinates and subtracts intersection before adding the kept area.
// Both remove matches at equality. SAHI also drops NaN overlaps.
// Input is one class of ordered, finite [x1,y1,x2,y2,score] rows. Ties keep input
// order. Pass rows in the desired tie order to match an external sorter.
enum class SliceMetric { IoS, IoU, SahiIoS, SahiIoU };

inline std::vector<int> slice_nms(const std::vector<std::array<float,5>>& rows,
                                  float t, SliceMetric metric = SliceMetric::IoS) {
    if (!(t >= 0 && t <= 1) || rows.size() > std::size_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Invalid threshold or input length");
    const int n = static_cast<int>(rows.size());
    std::vector<int> keep, order;
    keep.reserve(n);
    bool sorted = true;
    for (int i = 1; i < n; ++i)
        if (rows[i-1][4] < rows[i][4]) { sorted = false; break; }
    if (!sorted) {
        order.resize(n);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b) {
            return rows[a][4] > rows[b][4];
        });
    }
    if (!n) return {};
    if (t == 0) return {sorted ? 0 : order.front()};

    const bool sahi = metric == SliceMetric::SahiIoU || metric == SliceMetric::SahiIoS;
    const bool ios = metric == SliceMetric::IoS || metric == SliceMetric::SahiIoS;
    const float pad = sahi ? 0.f : 1.f;
    bool empty_kept = false;

    // A small box inside a much larger one has IoS=1 even if their
    // centers are far apart. Index each kept x interval, including its
    // last pixel. Positive overlap requires a shared bin. Hash collisions
    // only add exact tests. Each interval visits at most one full ring.
    constexpr int slots = 128;
    auto bin = [](double x) {
        return static_cast<int>(std::clamp(std::floor(x/32.), -1.e9, 1.e9));
    };
    struct Entry { int id; float area; std::size_t next; };
    // Zero terminates a chain. Keep links as indices across reallocations.
    std::array<std::size_t,slots> heads{};
    std::vector<Entry> entries;
    entries.reserve(2*rows.size()+1);
    entries.push_back({});
    for (int rank = 0; rank < n; ++rank) {
        const int id = sorted ? rank : order[rank];
        const auto& a = rows[id];
        const int lo = bin(a[0]), hi = std::min(lo+slots-1,bin(double(a[2])+pad));
        const float area = (a[2]-a[0]+pad)*(a[3]-a[1]+pad);
        // In SAHI, 0/0 < t is false. Empty boxes need a global check
        // because their projections may be disjoint.
        if (sahi) {
            if (ios && empty_kept) continue;
            if (area == 0) {
                if (empty_kept || (ios && !keep.empty())) continue;
                empty_kept = true;
            }
        }
        bool drop = false;
        for (int k = lo; k <= hi && !drop; ++k) {
            for (auto j = heads[unsigned(k) & (slots-1)]; j; j = entries[j].next) {
                const auto& e = entries[j];
                const auto& b = rows[e.id];
                const float h = std::min(a[3],b[3])-std::max(a[1],b[1])+pad;
                if (h <= 0) continue;
                const float w = std::min(a[2],b[2])-std::max(a[0],b[0])+pad;
                if (w <= 0) continue;
                const float inter = w*h;
                const float denom = ios ? std::min(area,e.area) :
                    (sahi ? (area-inter)+e.area : area+e.area-inter);
                if (inter/denom >= t) { drop = true; break; }
            }
        }
        if (drop) continue;
        keep.push_back(id);
        for (int k = lo; k <= hi; ++k) {
            auto& head = heads[unsigned(k) & (slots-1)];
            entries.push_back({id,area,head});
            head = entries.size()-1;
        }
    }
    return keep;
}
} // namespace flash
