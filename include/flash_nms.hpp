#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "flash_grid.hpp"

namespace flash {

namespace detail {

template<class T, bool opencv_rect2d, bool inclusive_pixels, class Link, class Labels>
std::vector<int> hard_index(const std::vector<std::array<T, 5>>& boxes, T threshold,
                          bool stable_ties, const Labels& labels) {
    constexpr bool by_class = !std::is_same_v<Labels, std::nullptr_t>;
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    static_assert(!opencv_rect2d || (std::is_same_v<T, double> && !inclusive_pixels));
    constexpr T pad = inclusive_pixels ? T(1) : T(0);
    if constexpr (opencv_rect2d) {
        if (!stable_ties) throw std::invalid_argument("OpenCV requires stable ties");
    }
    if (!(threshold >= 0 && threshold <= 1) ||
        boxes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Invalid threshold or input length");
    if (boxes.empty()) return {};
    if (boxes.size() == 1) return {0};
    const int n = static_cast<int>(boxes.size());

    constexpr bool fp32 = std::is_same_v<T, float> && sizeof(T) == 4 &&
                          std::numeric_limits<T>::is_iec559;

    // A score-only sort may permute ties even when scores are monotone.
    bool ranked = stable_ties;
    // Widened FP32 scores can use the same lossless key with FP64 boxes.
    constexpr bool ieee_float = sizeof(float) == 4 && std::numeric_limits<float>::is_iec559;
    bool compact = stable_ties && ieee_float && !inclusive_pixels;
    T low = boxes[0][0], high = boxes[0][2];
    double sum_width = 0;
    // Reuse the area from the safety check in both search directions.
    std::unique_ptr<T[]> areas(new T[n]);
    bool safe = true;
    for (int i = 0; i < n; ++i) {
        const auto& b = boxes[i];
        low = std::min(low, b[0]);
        high = std::max(high, b[2]);
        const double length = double(b[2]) - b[0] + pad;
        sum_width += length;
        if (i && boxes[i - 1][4] < b[4]) ranked = false;
        if constexpr (fp32) compact &= b[4] > 0;
        else compact &= b[4] > 0 && b[4] <= std::numeric_limits<float>::max()
                     && T(float(b[4])) == b[4];
        const T area = (b[2] - b[0] + pad) * (b[3] - b[1] + pad);
        areas[i] = area;
        if constexpr (opencv_rect2d) safe &= area > std::numeric_limits<double>::epsilon();
        else safe &= (b[0] == b[2] || b[1] == b[3]) || area >= std::numeric_limits<T>::min();
    }
    const bool peaks = compact && fp32 && !ranked;
    // Widen the geometric bound for overlap rounding. The OpenCV
    // comparison rounds through FP32 even with double coordinates.
    using Precision = std::conditional_t<opencv_rect2d, float, T>;
    const double slack = std::sqrt(double(std::numeric_limits<Precision>::epsilon()));
    const double t = double(threshold) - slack;
    const double ratio = safe && t > 0 ? (1 - t) / t : 0;
    const double extent = double(high) - low + pad;
    const double magnitude = std::max(std::abs(double(low)), std::abs(double(high))) + pad;
    // Keep the Rect2d empty-rectangle and rounded-IoU policy on the live
    // index. Streaming uses geometric early rejection and stable input order.
    const bool can_stream = ranked && !opencv_rect2d && !by_class;
    const double diameter = (sum_width / n) * ratio;
    // With class keys, use one mean query diameter per bin and target
    // one slot per row before the usual cap for the peak scan.
    const double span = by_class ? n * diameter : extent;
    auto grid = detail::plan(n, span, diameter, ratio, magnitude, can_stream, peaks);
    if constexpr (by_class) grid.backward = ranked && grid.scale != 0;
    const int slots = grid.slots;
    const double scale = grid.scale;
    Lists<Link> lists(slots, n);
    auto& head = lists.head;
    auto& next = lists.next;
    std::vector<int> keep;
    keep.reserve(n);

    auto center = [&](const auto& b) { return (double(b[0]) + b[2]) * scale; };
    // Apply one overlap predicate in either search direction.
    auto conflict = [&](const auto& a, T size, const auto& b, T other, bool early = false) {
        const T w = std::min(a[2], b[2]) - std::max(a[0], b[0]) + pad;
        const T h = std::min(a[3], b[3]) - std::max(a[1], b[1]) + pad;
        if (early && (w <= 0 || h <= 0)) return false;
        T inter = std::max(T(0), w) * std::max(T(0), h);
        T sum = size + other;
        // The sum can overflow even when both areas and their union fit.
        // Halve all three terms only in that case to preserve normal rounding.
        if (sum > std::numeric_limits<T>::max()) {
            sum = size * T(.5) + other * T(.5);
            inter *= T(.5);
        }
        const T total = sum - inter;
        const T iou = inter / (total == 0 ? T(1) : total);
        if constexpr (opencv_rect2d) {
            const float overlap = sum <= std::numeric_limits<double>::epsilon()
                                ? 1.f : 1.f - float(1.0 - iou);
            return overlap > float(threshold);
        }
        return iou > threshold;
    };
    auto window = [&](const auto& a, double cx) {
        if (!scale) return std::pair<int, int>{0, 0};
        double radius = (double(a[2]) - a[0] + pad) * grid.ratio * scale;
        if constexpr (std::is_same_v<T, double>) {
            // The IoU slack scales with width. For a box just a few ULPs wide,
            // rounding either scaled center can exceed that slack. Expand the
            // query in bin units for both center sums/products and endpoints.
            radius += 8 * std::numeric_limits<double>::epsilon() * (std::abs(cx) + radius);
        }
        const int first = int(cx - radius);
        return std::pair<int, int>{first, std::min(int(cx + radius), first + slots - 1)};
    };

    // Stream in greedy order, indexing only survivors.
    if (grid.backward) {
        for (int i = 0; i < n; ++i) {
            const auto& a = boxes[i];
            const T size = areas[i];
            const double cx = center(a);
            const auto [first, last] = window(a, cx);
            const unsigned offset = class_key(labels, i);
            auto suppresses = [&](int k) {
                for (int j = head[address(k, offset, slots)]; j >= 0; j = next[j]) {
                    if constexpr (by_class) if (labels[i] != labels[j]) continue;
                    if (conflict(a, size, boxes[j], areas[j], true)) return true;
                }
                return false;
            };
            // Search the home slot first and skip its aliases on wraparound.
            const int home = int(cx);
            if (suppresses(home)) continue;
            // The capped window may contain an alias of home instead.
            const int pivot = first + int((unsigned(home) - unsigned(first)) & (slots - 1));
            int k = first;
            while (k < pivot && !suppresses(k)) ++k;
            if (k != pivot) continue;
            k = pivot + 1;
            while (k <= last && !suppresses(k)) ++k;
            if (k > last) {
                lists.insert(address(home, offset, slots), i);
                keep.push_back(i);
            }
        }
        return keep;
    }

    auto slot_for = [&](int bin, int i) {
        return address(bin, class_key(labels, i), slots);
    };
    auto insert = [&](int i) {
        const int slot = slot_for(scale ? int(center(boxes[i])) : 0, i);
        lists.insert(slot, i);
        return slot;
    };
    // IEEE positive scores order by bits. Lower row IDs win ties.
    auto key = [&](int id) {
        std::uint32_t bits = 0;
        const float score = float(boxes[id][4]);
        if constexpr (ieee_float) std::memcpy(&bits, &score, sizeof(bits));
        return (std::uint64_t(bits) << 32) | ~std::uint32_t(id);
    };
    struct Rank { T score; int id; };
    std::vector<Rank> order;
    std::vector<std::uint64_t> keys;
    if (!ranked && compact && !peaks) {
        // Ascending complement puts the best score first and the original
        // index in the low 32 bits. The coordinates retain full precision.
        keys.reserve(n);
        for (int i = 0; i < n; ++i) keys.push_back(~key(i));
        std::sort(keys.begin(), keys.end());
    } else if (!ranked && !peaks) {
        order.reserve(n);
        for (int i = 0; i < n; ++i) order.push_back({boxes[i][4], i});
        std::sort(order.begin(), order.end(), [stable_ties](Rank a, Rank b) {
            if (stable_ties && a.score == b.score) return a.id < b.id;
            return a.score > b.score;
        });
    }
    std::vector<std::uint64_t> peak(peaks ? slots : 0);
    for (int i = 0; i < n; ++i) {
        const int slot = insert(i);
        if (peaks) peak[slot] = std::max(peak[slot], key(i));
    }
    constexpr int removed = -2;
    int cursor = 0;
    while (true) {
        int id;
        if (peaks) {
            std::uint64_t best = 0;
            for (auto p : peak) best = std::max(best, p);
            if (!best) break;
            id = int(~std::uint32_t(best));
        } else {
            do {
                if (cursor == n) return keep;
                if (ranked) id = cursor;
                else if (compact) id = int(std::uint32_t(keys[cursor]));
                else id = order[cursor].id;
                ++cursor;
            } while (next[id] == removed);
        }
        keep.push_back(id);
        const auto& a = boxes[id];
        const T size = areas[id];
        const auto [first, last] = window(a, scale ? center(a) : 0);
        for (int k = first; k <= last; ++k) {
            const int slot = slot_for(k, id);
            int live = -1;
            std::uint64_t best = 0;
            for (int j = head[slot]; j >= 0;) {
                const int successor = next[j];
                // The FP32 peak scan revisits the winner in a short list.
                // Skip its IoU there. For FP64 a uniform loop was faster.
                bool same = true;
                if constexpr (by_class) same = labels[id] == labels[j];
                const bool overlap = (!fp32 || j != id) && same &&
                                     conflict(a, size, boxes[j], areas[j]);
                const bool drop = j == id || overlap;
                next[j] = drop ? removed : live;
                live = drop ? live : j;
                if (peaks && !drop) best = std::max(best, key(j));
                j = successor;
            }
            head[slot] = live;
            if (peaks) peak[slot] = best;
        }
    }
    return keep;
}

template<class T, bool opencv_rect2d, bool inclusive_pixels, class Labels>
std::vector<int> nms_impl(const std::vector<std::array<T, 5>>& boxes, T threshold,
                          bool stable_ties, const Labels& labels) {
    if (boxes.size() <= std::size_t(std::numeric_limits<int>::max()) &&
        short_links(int(boxes.size())))
        return hard_index<T, opencv_rect2d, inclusive_pixels, std::int16_t>(
            boxes, threshold, stable_ties, labels);
    return hard_index<T, opencv_rect2d, inclusive_pixels, int>(
        boxes, threshold, stable_ties, labels);
}
}  // namespace detail

// Rows are finite [left, top, right, bottom, score] with ordered corners.
// Return original indices in greedy order. NMS-Bench uses score-only sort.
// For OpenCV Rect2d parity, use nms<double, true> with stable ties,
// positive float scores and corners that round-trip through width/height.
// inclusive_pixels counts the final pixel in each extent (RetinaFace).
// Add one after subtraction to preserve the reference FP32 rounding.
template<class T, bool opencv_rect2d = false, bool inclusive_pixels = false>
std::vector<int> nms(const std::vector<std::array<T, 5>>& boxes, T threshold,
                     bool stable_ties = true) {
    return detail::nms_impl<T, opencv_rect2d, inclusive_pixels>(boxes, threshold, stable_ties, nullptr);
}

// Detection API: discard nonpositive extents before ranking or indexing.
// Keep original row IDs even when the input has already been class-offset.
template<typename T, bool opencv_rect2d = false>
std::vector<int> nms_valid(const std::vector<std::array<T, 5>>& boxes, T threshold,
                           bool stable_ties = true) {
    if (boxes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Invalid input length");
    const auto valid = [](const auto& b) { return b[2] > b[0] && b[3] > b[1]; };
    const auto first = std::find_if_not(boxes.begin(), boxes.end(), valid);
    if (first == boxes.end())
        return nms<T, opencv_rect2d>(boxes, threshold, stable_ties);

    std::vector<std::array<T, 5>> rows;
    std::vector<int> original;
    rows.reserve(boxes.size());
    original.reserve(boxes.size());
    for (int i = 0; i < static_cast<int>(boxes.size()); ++i) {
        if (!valid(boxes[i])) continue;
        rows.push_back(boxes[i]);
        original.push_back(i);
    }
    auto keep = nms<T, opencv_rect2d>(rows, threshold, stable_ties);
    for (int& id : keep) id = original[id];
    return keep;
}

}  // namespace flash
