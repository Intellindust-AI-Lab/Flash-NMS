#pragma once
#include "flash_grid.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace flash {
namespace detail {

// Compact ranks preserve original order. Mask only the sign of zero.
inline std::uint64_t linear_key(float score, int rank) {
    std::uint32_t bits;
    std::memcpy(&bits, &score, sizeof bits);
    return (std::uint64_t(bits & 0x7fffffffu) << 32) | ~std::uint32_t(rank);
}

template<class Link, class Rect, class Labels>
void linear_index(const std::vector<Rect>& boxes, const std::vector<float>& scores,
                  const Labels& labels, std::vector<float>& updated, float floor,
                  float threshold, std::vector<int>& ids, std::size_t top_k,
                  const int* source, int count) {
    constexpr bool by_class = !std::is_same_v<Labels, std::nullptr_t>;
    auto row = [source](int j) { return source ? source[j] : j; };
    struct State { int area; float score; };
    std::unique_ptr<State[]> live(new State[count]);
    int low = boxes[row(0)].x, high = low;
    double sum_width = 0;
    for (int i = 0; i < count; ++i) {
        const int j = row(i);
        const auto& b = boxes[j];
        low = std::min(low, b.x);
        high = std::max(high, b.x + b.width);
        sum_width += b.width;
        live[i] = {b.width * b.height, scores[j]};
    }
    const double t = std::min(1., double(threshold)) -
                     std::sqrt(double(std::numeric_limits<float>::epsilon()));
    const double ratio = t > 0 ? (1 - t) / t : 0;
    const double magnitude = std::max(std::abs(double(low)), std::abs(double(high)));
    const double diameter = (sum_width / count) * ratio;
    const double span = by_class ? count * diameter : double(high) - low;
    const auto grid = detail::plan(count, span, diameter, ratio, magnitude, false, true);
    const int slots = grid.slots;
    const double scale = grid.scale;
    Lists<Link> lists(slots, count);
    std::vector<std::uint64_t> peak(slots, 0);
    for (int i = 0; i < count; ++i) {
        const int j = row(i);
        const auto& b = boxes[j];
        // Two empty rectangles of the same class always meet in bin zero.
        const int bin = live[i].area ? int((2. * b.x + b.width) * scale) : 0;
        const int s = address(bin, class_key(labels, j), slots);
        lists.insert(s, i);
        peak[s] = std::max(peak[s], linear_key(live[i].score, i));
    }
    while (ids.size() < top_k) {
        const auto best = *std::max_element(peak.begin(), peak.end());
        if (!best) break;
        const int i = int(~std::uint32_t(best));
        const int id = row(i);
        ids.push_back(id);
        updated.push_back(live[i].score);
        if (ids.size() == top_k) break;
        const auto& a = boxes[id];
        const int right = a.x + a.width, bottom = a.y + a.height;
        const unsigned offset = class_key(labels, id);
        int first = 0, last = 0;
        if (slots > 1 && live[i].area) {
            const double center = (double(a.x) + right) * scale;
            const double radius = a.width * grid.ratio * scale;
            first = int(center - radius);
            last = std::min(int(center + radius), first + slots - 1);
        }
        for (int bin = first; bin <= last; ++bin) {
            const int s = address(bin, offset, slots);
            std::uint64_t next_peak = 0;
            int kept = -1;
            for (int j = lists.head[s]; j >= 0;) {
                const int next = lists.next[j];
                if (j == i) { j = next; continue; }
                const int other = row(j);
                bool same = true;
                if constexpr (by_class) same = labels[id] == labels[other];
                if (same) {
                    const auto& b = boxes[other];
                    const int w = std::min(right, b.x + b.width) - std::max(a.x, b.x);
                    const int h = std::min(bottom, b.y + b.height) - std::max(a.y, b.y);
                    const int sum = live[i].area + live[j].area;
                    if ((w > 0 && h > 0) || !sum) {
                        const int inter = sum ? w * h : 0;
                        const double iou = sum ? double(inter) / (sum - inter) : 1.;
                        const float overlap = 1.f - float(1. - iou);
                        if (overlap > threshold) {
                            live[j].score *= 1.f - overlap;
                        }
                    }
                }
                const bool drop = live[j].score < floor;
                lists.next[j] = static_cast<Link>(kept);
                kept = drop ? kept : j;
                next_peak = std::max(next_peak, drop ? 0 : linear_key(live[j].score, j));
                j = next;
            }
            lists.head[s] = static_cast<Link>(kept);
            peak[s] = next_peak;
        }
    }
}

template<class Rect, class Labels>
void linear_impl(const std::vector<Rect>& boxes, const std::vector<float>& scores,
                 const Labels& labels, std::vector<float>& updated, float floor,
                 float threshold, std::vector<int>& ids, std::size_t top_k) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    if (boxes.size() != scores.size() || boxes.size() > std::numeric_limits<int>::max()
        || !(floor >= 0) || !(threshold >= 0))
        throw std::invalid_argument("Invalid Soft-NMS arguments");
    ids.clear();
    updated.clear();
    const int n = int(scores.size());
    int count = 0;
    for (float score : scores) count += score >= floor;
    if (!count) return;
    if (count == 1) {
        int i = 0;
        while (!(scores[i] >= floor)) ++i;
        ids.push_back(i);
        updated.push_back(scores[i]);
        return;
    }
    top_k = top_k ? std::min(top_k, std::size_t(count)) : count;
    ids.reserve(top_k);
    updated.reserve(top_k);
    // Only filtered inputs need a map from compact ranks back to source rows.
    std::unique_ptr<int[]> source(count == n ? nullptr : new int[count]);
    if (source) {
        for (int i = 0, j = 0; j < count; ++i) {
            source[j] = i;
            j += scores[i] >= floor;
        }
    }
    if (short_links(count))
        linear_index<std::int16_t>(boxes, scores, labels, updated, floor, threshold,
                                   ids, top_k, source.get(), count);
    else
        linear_index<int>(boxes, scores, labels, updated, floor, threshold,
                          ids, top_k, source.get(), count);
}
} // namespace detail

// Integer Rect (x,y,width,height), finite scores, nonnegative extents and
// representable int corners, spans and pairwise area sums. Keep outputs
// separate from inputs. Ties favor the earlier row. Zero top_k is unlimited.
template<class Rect>
void linear(const std::vector<Rect>& boxes, const std::vector<float>& scores,
            std::vector<float>& updated, float floor, float threshold,
            std::vector<int>& ids, std::size_t top_k = 0) {
    detail::linear_impl(boxes, scores, nullptr, updated, floor, threshold, ids, top_k);
}
} // namespace flash
