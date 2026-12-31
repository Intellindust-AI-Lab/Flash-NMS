#pragma once
#include "flash_linear.hpp"

namespace flash {

// Linear Soft-NMS on unshifted integer rectangles. The global score
// order, tie rule, floor and top_k are the same as for linear().
template<class Rect, class Label>
void batched_linear(const std::vector<Rect>& boxes, const std::vector<float>& scores,
                    const std::vector<Label>& labels, std::vector<float>& updated,
                    float floor, float threshold, std::vector<int>& ids,
                    std::size_t top_k = 0) {
    static_assert(std::is_integral_v<Label>);
    if (labels.size() != boxes.size())
        throw std::invalid_argument("Expected one class ID per box");
    if (labels.empty() || std::all_of(labels.begin(), labels.end(),
                                    [&](Label l) { return l == labels[0]; }))
        return linear(boxes, scores, updated, floor, threshold, ids, top_k);
    detail::linear_impl(boxes, scores, labels, updated, floor, threshold, ids, top_k);
}
} // namespace flash
