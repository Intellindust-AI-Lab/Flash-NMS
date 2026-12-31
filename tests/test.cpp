#include "flash_nms.hpp"
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>

// Independent quadratic reference with the same arithmetic and tie contract.
template <class T>
void check(const std::vector<std::array<T, 5>>& boxes, T threshold, bool stable) {
    std::vector<int> ids(boxes.size()), ref;
    std::iota(ids.begin(), ids.end(), 0);
    std::sort(ids.begin(), ids.end(), [&](int a, int b) {
        if (stable && boxes[a][4] == boxes[b][4]) return a < b;
        return boxes[a][4] > boxes[b][4];
    });
    for (int i : ids) {
        const auto& a = boxes[i];
        bool ok = true;
        for (int j : ref) {
            const auto& b = boxes[j];
            T w = std::max(T(0), std::min(a[2], b[2]) - std::max(a[0], b[0]));
            T h = std::max(T(0), std::min(a[3], b[3]) - std::max(a[1], b[1]));
            T total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h;
            if (total > 0 && w * h / total > threshold) {
                ok = false;
                break;
            }
        }
        if (ok) ref.push_back(i);
    }
    if (flash::nms(boxes, threshold, stable) != ref) throw std::runtime_error("ID mismatch");
}

template <class T> int exercise() {
    std::mt19937 rng(99);
    int tests = 0;
    for (int n : {0, 1, 2, 23, 24, 39, 40, 107, 108, 256, 257, 900})
        for (int layout = 0; layout < 7; ++layout) {
            std::vector<std::array<T, 5>> boxes;
            for (int j = 0; j < n; ++j) {
                T offset = layout == 0   ? 7680 * (j % 80)
                           : layout == 1 ? -32768 * (j % 12)
                           : layout == 2 ? 2e8
                                         : 0;
                T x = offset + T(int(rng() % 100) - 50), y = T(rng() % 90);
                T w = layout == 3 ? 0 : layout == 4 ? 90000 : T(rng() % 140 + 1);
                T h = T(rng() % 120 + 1);
                T score = layout == 5 ? -T(j % 4) : T(1 + rng() % 12) / 16;
                boxes.push_back({x, y, x + w, y + h, score});
                if (layout == 6) boxes.back() = {0, 0, 10, j % 2 ? T(7) : T(10), score};
            }
            for (double t : {0., .2, .5, .65, .7, .99, 1.})
                for (bool stable : {true, false}) {
                    check(boxes, T(t), stable);
                    ++tests;
                }
        }
    return tests;
}

template<class T> int check_area_sum_overflow() {
    using Rows = std::vector<std::array<T, 5>>;
    using IDs = std::vector<int>;
    // Both areas and the union fit, but the sum overflows even for the nested pair.
    const T height = std::ldexp(T(3), std::numeric_limits<T>::max_exponent - 2);
    Rows rows{{0, 0, 1, height, 1}, {0, 0, 1, height, T(.75)},
              {0, 0, 1, height / 2, T(.5)}};
    if (flash::nms(rows, T(.5)) != IDs{0, 2} ||
        flash::nms(rows, std::nextafter(T(.5), T(0))) != IDs{0} ||
        flash::nms(rows, T(1)) != IDs{0, 1, 2})
        throw std::runtime_error("IoU with overflowing area sum");
    return 3;
}

// Separate OpenCV semantics from the default mathematical IoU contract.
void check_opencv() {
    using Rows = std::vector<std::array<double, 5>>;
    using IDs = std::vector<int>;
    Rows empty{{0, 0, 0, 20, .75}, {512, 0, 512, 20, .5}};
    if (flash::nms(empty, .7) != IDs{0, 1} ||
        flash::nms<double, true>(empty, .7) != IDs{0})
        throw std::runtime_error("Zero-area rule");
    Rows boundary{{0, 0, 1, 1, .75}, {0, 0, .70000000076, 1, .5}};
    if (flash::nms(boundary, .7) != IDs{0} ||
        flash::nms<double, true>(boundary, .7) != IDs{0, 1})
        throw std::runtime_error("Overlap rounding");
    Rows ties(20, {0, 0, 10, 10, .5});
    if (flash::nms<double, true>(ties, .7) != IDs{0})
        throw std::runtime_error("Stable order");
}

// Exercise both sides of every sparse-index dispatch boundary against the
// independent quadratic oracle. Repeated locations keep these tests small.
int check_sparse() {
    using Rows = std::vector<std::array<float, 5>>;
    int tests = 0;
    auto run = [&](const Rows& rows, float threshold, bool stable = true) {
        check(rows, threshold, stable);
        ++tests;
    };
    // Distinct areas, suppressed rows and a negative bin. Area lookups must
    // use the input row even after a winner has skipped several duplicates.
    Rows offsets{{-7680,0,-7678,2,6}, {-7680,0,-7678,2,5},
                 {7680,0,7686,6,4}, {7680,0,7685,5,3},
                 {-7680,0,-7676,4,2}, {-7680,0,-7677,3,1}};
    run(offsets, .5f);
    std::swap(offsets[0], offsets[4]);
    run(offsets, .5f);
    // Ranked, sparse image with a home bin on either side of a slot wrap.
    // The identical-height neighbor overlaps above threshold across the bin
    // boundary. Swapping tied rows must still favor the first input row.
    for (float sign : {-1.f, 1.f}) {
        const float x = sign * 80.f;
        Rows wrap{{x-6,0,x+4,10,1}, {x-4,0,x+6,10,1},
                  {-7680,0,-7670,10,.8f}, {7680,0,7690,10,.7f}};
        run(wrap, .5f);
        std::swap(wrap[0], wrap[1]);
        run(wrap, .5f);
    }
    auto layout = [](int n, float low, float high) {
        Rows rows;
        for (int i = 0; i < n; ++i) {
            const float x = i % 3 == 0 ? low : i % 3 == 1 ? high - 32 : 0.f;
            const float y = float(i % 11) * 16;
            rows.push_back({x, y, x + 32, y + 32, float(i % 7) / 8});
        }
        return rows;
    };
    for (int n : {511, 512, 513, 4095, 4096, 4097}) {
        for (float width : {65536.f, std::nextafter(65536.f, 1e8f)}) {
            auto rows = layout(n, 0, width);
            run(rows, std::nextafter(.5f, 0.f));
            run(rows, .5f);
            run(rows, .7f);
            // Unique scores keep the score-only order independent of the STL.
            for (int i = 0; i < n; ++i) rows[i][4] = float(n - i);
            run(rows, .7f, false);
            run(rows, .7f);
        }
    }
    // The 7,680 class offset is a multiple of the live ring's period.
    // Test a presorted prefix, including score ties and duplicate detections.
    for (int n : {511, 512, 513, 1000, 4095}) {
        Rows rows;
        for (int i = 0; i < n; ++i) {
            float shift = 7680.f * (i % 157);
            float x = shift + (i / 157) % 3;
            rows.push_back({x, shift, x + 32, shift + 20, 1.f - float(i / 4) / n});
        }
        run(rows, .7f);
        run(rows, std::nextafter(.5f, 0.f));
        // A late inversion must disable the presorted shortcut.
        rows.back()[4] = 2.f;
        run(rows, .7f);
    }
    for (float limit : {1e8f, std::nextafter(1e8f, 2e8f)}) {
        run(layout(4096, -limit, 0), .7f);
        run(layout(4096, 0, limit), .7f);
    }

    // Stress distant centers, nearby duplicates, empty boxes and tied scores
    // at the wrap distance of the former fixed grid.
    Rows collision;
    for (int i = 0; i < 4097; ++i) {
        const float center = float(i % 9 - 4) * (32768 * 128) + (i % 2 ? -2 : 2);
        const float y = float(i % 5) * 48;
        const float right = center + (i % 113 ? 32 : -32);
        collision.push_back({center - 32, y, right, y + 32, float(i % 11 - 5) / 16});
    }
    run(collision, .7f);
    std::stable_sort(collision.begin(), collision.end(),
                     [](const auto& a, const auto& b) { return a[4] > b[4]; });
    run(collision, .7f);

    // Strict IoU threshold equality, adjacent FP32 values, and a window
    // large enough to cover every slot. A tie retains the earlier row.
    Rows boundary(4096, {0, 0, 10, 10, .5f});
    boundary[1] = {0, 0, 10, 7, .5f};
    boundary[2] = {35000004, 35000004, 35000008, 35000008, .5f};
    boundary[3] = boundary[2];
    boundary[4] = {-20000000, 0, 20000000, 10, .5f};
    run(boundary, std::nextafter(.7f, 0.f));
    run(boundary, .7f);
    run(boundary, std::nextafter(.7f, 1.f));
    return tests;
}

template<typename T, bool cv = false>
int check_valid() {
    using Rows = std::vector<std::array<T, 5>>;
    int count = 0;
    auto expect = [&](const Rows& rows, std::vector<int> expected, bool stable = true) {
        if (flash::nms_valid<T, cv>(rows, T(.85), stable) != expected)
            throw std::runtime_error("Invalid box filtering or original index mismatch");
        ++count;
    };
    expect({}, {});
    expect({{1, 1, 1, 5, 1}}, {});
    expect({{0, 2, 3, 2, 1}, {4, 0, 1, 3, 1}, {1, 5, 2, 0, 1}}, {});
    expect({{0, 0, 1, 1, 1}}, {0});
    expect({{0, 0, 10, 10, 1}, {0, 0, 10, 10, 2}}, {1});
    expect({{0, 0, 0, 1, 5}, {0, 0, 10, 10, 3}, {0, 0, 10, 10, 3},
            {4, 0, 1, 1, 5}, {7680, 7680, 7690, 7690, 4}, {0, 1, 1, 1, 6}}, {4, 1});
    if constexpr (!cv)
        expect({{0, 0, 10, 10, 1}, {1, 0, 1, 1, 3}, {0, 0, 10, 10, 2}}, {2}, false);
    Rows wide(4098, {0, 0, 1, 1, 1});
    wide[1][2] = 0;
    wide.back() = {76800, 0, 76801, 1, 2};
    expect(wide, {4097, 0});
    return count;
}

// The same count can take different directions. Compare each input with
// independent exhaustive greedy NMS in its own input order.
int check_adaptive_grid() {
    using Rows = std::vector<std::array<float, 5>>;
    int cases = 0;
    std::mt19937 gen(163);
    for (int n : {2, 16, 17, 39, 40, 107, 108, 256, 257, 500, 511, 512, 513, 900}) {
        for (float gap : {0.f, 64.f, 7680.f, 131072.f}) {
            Rows a;
            for (int i = 0; i < n; ++i) {
                float x = gap * (i%71 - 34) + int(gen()%256) - 128;
                float y = int(gen()%127) - 63;
                float w = i%23 == 0 ? 0.f : float(8 + gen()%240);
                a.push_back({x,y,x+w,y+float(gen()%100),float(n/3-i/3)});
                if (i && i%11 == 0) a[i] = a[i-1];
            }
            for (float t : {.5f, .65f, .7f, .85f, 1.f}) {
                check(a,t,true);
                ++cases;
            }
            std::swap(a[0],a.back());
            a.back()[2] = 2.e8f;
            check(a,.7f,true);
            ++cases;
        }
    }
    return cases;
}

int check_geometry() {
    using flash::detail::plan;
    auto grid = [](double extent, double diameter) {
        return plan(64, extent, diameter, 1, extent, true, false);
    };
    const auto sparse = grid(4096, 8);
    const auto dense = grid(128, 8);
    const auto scaled = grid(512, 32);
    if (!sparse.backward || dense.backward || sparse.slots == dense.slots ||
        scaled.slots != dense.slots || scaled.scale * 4 != dense.scale ||
        grid(512, 8).backward || plan(64, 4096, 8, 1, 4096, false, true).backward)
        throw std::runtime_error("Geometry and ordering must determine the grid");
    for (auto g : {grid(0, 8), grid(128, 0), grid(1e200, 1),
                   grid(1e-250, 1e-250), grid(128, std::numeric_limits<double>::infinity())})
        if (g.slots != 1 || g.scale != 0 || g.backward)
            throw std::runtime_error("Unsafe geometry must use a single list");
    using Rows = std::vector<std::array<double, 5>>;
    Rows tiny{{0, 0, 1e-10, 1e-10, 1}, {1, 0, 1 + 1e-10, 1e-10, .5}};
    if (flash::nms<double, true>(tiny, .7) != std::vector<int>{0})
        throw std::runtime_error("Disjoint tiny Rect2d inputs");
    check(tiny, .7, true);
    Rows extreme{{0, 0, 1e-250, 1e250, 1}, {0, 0, 1e-250, 1e250, .5}};
    check(extreme, .7, true);
    Rows near{{0, 0, 1, 1, 1}, {.999999999, 0, 2, 1, .75}, {1e30, 0, 1e30, 1, .5}};
    check(near, 1e-12, true);
    return 10;
}

// Widened float scores can be sorted as integer keys. A genuinely
// higher-precision score must never be rounded into a tie.
void check_rank_precision() {
    using Rows = std::vector<std::array<double, 5>>;
    for (double score : {double(.7f), std::nextafter(double(.7f), 1.),
                         1e-100, 1e100, -1., 0.}) {
        Rows rows{{0,0,4,4,double(.7f)}, {0,0,4,4,score}, {1,1,4,4,1.},
                  {9,9,10,10,double(.7f)}, {2,2,3,3,double(.7f)}};
        check(rows, .7, true);
        check(rows, .7, false);
    }
    Rows tied(40, {0,0,1,1,double(.7f)});
    tied.push_back({4,4,5,5,1.});
    if (flash::nms<double,true>(tied, .7) != std::vector<int>{40,0})
        throw std::runtime_error("Packed ranking must preserve early ties");
}

int main() {
    const int overflow_cases = check_area_sum_overflow<float>() + check_area_sum_overflow<double>();
    check_rank_precision();
    check_opencv();
    std::cout << overflow_cases + exercise<float>() + exercise<double>() + check_sparse() + check_adaptive_grid() + check_geometry() + 16
                 + check_valid<float>() + check_valid<double>() + check_valid<double, true>() << " cases passed\n";
}
