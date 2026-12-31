#pragma once

#include "flash_nms.hpp"

namespace flash {

// Class-aware hard NMS for one image. Use original xyxy coordinates.
// Return original indices in descending score order, breaking ties by row.
template<class T, class Label>
std::vector<int> batched_nms(const std::vector<std::array<T, 5>>& boxes,
                             const std::vector<Label>& classes, T threshold) {
    static_assert(std::is_integral_v<Label>, "Class IDs must be integral");
    if (classes.size() != boxes.size())
        throw std::invalid_argument("Expected one class ID per box");
    if (!(threshold >= 0 && threshold <= 1) ||
        boxes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Invalid threshold or input length");
    if (boxes.empty()) return {};
    if (std::all_of(classes.begin(), classes.end(), [&](Label c) { return c == classes[0]; }))
        return nms(boxes, threshold);

    return detail::nms_impl<T, false, false>(boxes, threshold, true, classes);
}
} // namespace flash
