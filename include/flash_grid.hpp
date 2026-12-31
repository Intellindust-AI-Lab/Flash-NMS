#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>
#include <type_traits>
#include <limits>

namespace flash {
namespace detail {

// All paths link original or compact row indices. Keep -1 for the end
// of a list and -2 for a removed hard candidate. No coordinate copies.
template<class Link> struct Lists {
    std::vector<Link> head;
    std::unique_ptr<Link[]> next;
    Lists(int slots, int n) : head(slots, Link(-1)), next(new Link[n]) {}
    void insert(int s, int i) {
        next[i] = head[s];
        head[s] = static_cast<Link>(i);
    }
};

inline bool short_links(int n) {
    return n <= int(std::numeric_limits<std::int16_t>::max()) + 1;
}

// For a fixed class, adding the hash permutes the circular addresses.
// Always test full label equality before computing or applying overlap.
template<class Labels>
inline unsigned class_key(const Labels& labels, int i) {
    if constexpr (std::is_same_v<Labels, std::nullptr_t>) return 0;
    else return static_cast<unsigned>(labels[i]) * 0x9e3779b9u;
}
inline int address(int bin, unsigned key, int slots) {
    return int((unsigned(bin) + key) & unsigned(slots - 1));
}

// E is the horizontal extent, W the mean projected search diameter.
// A grid with width b incurs W/b extra bin probes and n*b/E
// extra candidates per query under uniform spacing. Balance the terms
// on dense inputs. On sparse inputs avoid merging disjoint windows.
struct Grid {
    double scale, ratio;
    int slots;
    bool backward;
};

inline Grid plan(int n, double extent, double window, double ratio,
                 double magnitude, bool can_stream, bool peaks) {
    if (!(window > 0 && extent > 0 && std::isfinite(window) && std::isfinite(extent)))
        return {0, 0, 1, false};
    const double pitch = extent / n;
    const double width = std::min(window, std::sqrt(window * pitch));
    if (!(width > 0 && std::isfinite(width))) return {0, 0, 1, false};
    // Keep ring initialization linear. With local maxima, scanning S
    // heads trades off against visiting n/S candidates in each query.
    double target = std::min(double(n), extent / width);
    if (peaks) target = std::min(target, std::sqrt(n * (1 + window / width)));
    int slots = 1;
    while (slots < target && slots <= std::numeric_limits<int>::max() / 2)
        slots *= 2;
    const double scale = 0.5 / width;
    // Both query endpoints and one full wrap must fit signed indices.
    const double span = 2 * (1 + ratio);
    if (!std::isfinite(scale) || !(magnitude < std::numeric_limits<double>::max() / span) ||
        !(magnitude * scale * span < std::numeric_limits<int>::max() - slots))
        return {0, 0, 1, false};
    return {scale, ratio, slots, can_stream && window < pitch};
}

}  // namespace detail

}  // namespace flash
