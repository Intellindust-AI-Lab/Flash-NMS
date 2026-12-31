#include "flash_batched.hpp"
#include <iostream>
#include <numeric>
#include <random>

using IDs = std::vector<int>;
template<class T> using Rows = std::vector<std::array<T, 5>>;

// Independent all-pairs greedy reference, without offsets or binning.
template<class T, class Label>
void check(const Rows<T>& rows, const std::vector<Label>& classes, T threshold) {
    IDs order(rows.size()), expected;
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int i, int j) { return rows[i][4] > rows[j][4]; });
    for (int i : order) {
        const auto& a = rows[i];
        bool drop = false;
        for (int j : expected) {
            if (classes[i] != classes[j]) continue;
            const auto& b = rows[j];
            const T dx = std::max(T(0), std::min(a[2], b[2]) - std::max(a[0], b[0]));
            const T dy = std::max(T(0), std::min(a[3], b[3]) - std::max(a[1], b[1]));
            const T u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - dx*dy;
            if (u > 0 && dx*dy/u > threshold) {
                drop = true;
                break;
            }
        }
        if (!drop) expected.push_back(i);
    }
    if (flash::batched_nms(rows, classes, threshold) != expected)
        throw std::runtime_error("Class-aware output mismatch");
}

template<class T> void exercise() {
    check(Rows<T>{}, IDs{}, T(.5));
    Rows<T> same{{0,0,2,2,1}, {0,0,2,2,1}, {0,0,2,2,1}, {0,0,2,1,1}};
    // Labels sharing low bits must remain independent, including at IoU == t.
    check(same, IDs{1,5,1,1}, T(.5));
    same[2][4] = 2;
    check(same, std::vector<std::uint64_t>{1, (1ULL<<52)+1, 1, 1}, T(.5));
    check(same, IDs(4, 42), T(.5));
    // Already ranked, with one distinct hash slot per row. A tie must not
    // reorder rows even when every pair of boxes is identical.
    Rows<T> unique(37, {0,0,4,4,1});
    IDs tags_once(unique.size());
    std::iota(tags_once.begin(), tags_once.end(), -17);
    check(unique, tags_once, T(0));

    // A suppressed middle box must never become a link in the winner list.
    // The first and last boxes overlap below the threshold. Labels 1 and 9
    // share a slot, and both classes must keep their own two endpoints.
    Rows<T> chain{{0,0,4,4,3}, {0,0,4,4,3}, {1,0,5,4,2},
                  {1,0,5,4,2}, {2,0,6,4,1}, {2,0,6,4,1}};
    IDs interleaved{1,9,1,9,1,9};
    check(chain, interleaved, T(.5));
    std::reverse(chain.begin(), chain.end());
    check(chain, interleaved, T(.5));
    chain.front()[4] = -1;
    check(chain, interleaved, T(.5));
    // Ranked, concentrated labels force a spatial search even without sorting.
    Rows<T> dense(128, {0, 0, 1, 1, 1});
    IDs labels(dense.size(), 0);
    labels.back() = 128;
    check(dense, labels, T(.3));
    check(dense, labels, T(0));
    // Check both sides of the dense grid's normal-area guard. A width
    // below the guard may still have a normal product with a tall height.
    const T side = std::sqrt(std::numeric_limits<T>::min());
    for (T w : {side, std::nextafter(side, T(0)), side / 2}) {
        Rows<T> tiny(128, {0, 0, w, side * 4, 1});
        tiny[0][2] = w / 2;
        check(tiny, labels, T(.5));
    }
    // Cached areas must follow original rows across nonadjacent winners,
    // suppressed rows, and a change of score order.
    Rows<T> sizes{{0,0,2,2,5}, {0,0,2,2,4}, {0,0,4,4,3},
                  {0,0,3,3,2}, {0,0,4,4,1}};
    IDs size_labels{1,1,9,1,1};
    check(sizes, size_labels, T(.5));
    std::swap(sizes[1][4], sizes.back()[4]);
    check(sizes, size_labels, T(.5));
    // Cross a bin boundary on both sides of zero. Equal low bits force
    // different IDs into the same bucket. Wide and zero-area rows exercise
    // the ring and the numerical fallback.
    Rows<T> sweep;
    std::vector<std::int64_t> tags;
    for (int j = -96; j <= 96; ++j) {
        T x = T(j) / 8;
        sweep.push_back({x, -1, x + 4, 3, T(100 - j)});
        tags.push_back(j % 2 ? -7 : (std::int64_t(1) << 40) - 7);
    }
    sweep.push_back({-400, -1, 400, 3, 1});
    tags.push_back(-7);
    for (T t : {T(0), T(.3), T(.7), T(.85), T(1)}) check(sweep, tags, t);
    sweep.back() = {0, 0, std::numeric_limits<T>::min(), T(.5), 1};
    check(sweep, tags, T(.5));
    // A large FP32 class offset can round both endpoints together.
    Rows<T> narrow{{0,0,1,1,1}, {0,0,1,1,1}, {0,0,1,1,1}};
    check(narrow, IDs{4500,4500,4501}, T(.7));

    std::mt19937 rng(42);
    for (int n : {1, 2, 13, 127, 512}) {
        for (int pattern = 0; pattern < 6; ++pattern) {
            Rows<T> boxes;
            IDs ids;
            for (int i = 0; i < n; ++i) {
                T x = T(rng()%100)-50, y = T(rng()%100)-50;
                T score = pattern == 0 ? T(n-i) : T(rng()%12 + 1);
                if (pattern == 1) score = -score;
                boxes.push_back({x,y,x+T(rng()%120),y+T(rng()%120),score});
                ids.push_back(pattern == 2 ? i : pattern == 3 ? int(rng()%4)*1024 : int(rng()%5)-2);
            }
            for (T t : {T(0), T(1e-10), T(.3), T(.7), T(1)})
                check(boxes, ids, t);
        }
    }
}

int main() {
    // The two nested FP64 boxes have IoU 3/4. Rounding their centers can
    // separate their bins when the third row sets the mean window near 1.
    const double u = std::numeric_limits<double>::epsilon();
    const double x = 1 + u;
    for (double sign : {1., -1.}) {
        auto tiny_box = [&](int width, double score) {
            const double a = sign * x, b = sign * (x + width * u);
            return std::array<double, 5>{std::min(a, b), 0, std::max(a, b), 1, score};
        };
        Rows<double> edge{tiny_box(4, .9), tiny_box(3, .8), {0, 5, 6.999999503294652, 6, .7}};
        for (int pass = 0; pass < 2; ++pass) {
            check(edge, IDs{0, 0, 1}, .7);
            check(edge, IDs{0, 0, 0}, .7);
            // IoU equal to the threshold must still retain both rows.
            check(edge, IDs{0, 0, 1}, .75);
            check(edge, IDs{0, 0, 0}, .75);
            std::swap(edge[0][4], edge[1][4]);  // Ranked, then unsorted.
        }
    }
    for (int n : {32767, 32768, 32769, 65538}) {
        Rows<float> boxes(n, {0,0,6,6,.75f});
        IDs labels(n, 7);
        labels[n-2]=9;
        if (flash::batched_nms(boxes,labels,.7f) != IDs{0,n-2})
            throw std::runtime_error("ranked link width");
        boxes.back()[4]=1;
        if (flash::batched_nms(boxes,labels,.7f) != IDs{n-1,n-2})
            throw std::runtime_error("unsorted link width");
    }
    exercise<float>();
    exercise<double>();
    auto invalid = [](const IDs& labels, float threshold) {
        try {
            flash::batched_nms(Rows<float>{{0,0,1,1,1}}, labels, threshold);
        } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("Expected invalid_argument");
    };
    invalid({}, .5f);
    invalid({0}, -1.f);
    invalid({0}, 1.01f);
    invalid({0}, std::numeric_limits<float>::quiet_NaN());
    std::cout << "Class-aware greedy parity passed\n";
}
