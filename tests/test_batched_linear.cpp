#include "flash_batched_linear.hpp"
#include "flash_linear.hpp"
#include <iostream>
#include <map>
#include <random>
#include <tuple>
#include <cmath>

struct Box {
    int x, y, width, height;
};
using ID = std::int64_t;

// Independent per-class calls followed by a stable global merge.
void test(std::vector<Box> boxes, std::vector<float> scores, std::vector<ID> classes, float floor,
          float t, std::size_t limit = 0) {
    std::vector<int> ids{-1};
    std::vector<float> out{-1.f};
    flash::batched_linear(boxes, scores, classes, out, floor, t, ids, limit);
    std::map<ID, std::vector<int>> groups;
    for (int i = 0; i < int(boxes.size()); ++i)
        groups[classes[i]].push_back(i);
    std::vector<std::pair<float, int>> expected;
    for (const auto &group : groups) {
        const auto &rows = group.second;
        std::vector<Box> b;
        std::vector<float> s, u;
        std::vector<int> keep;
        for (int i : rows) {
            b.push_back(boxes[i]);
            s.push_back(scores[i]);
        }
        flash::linear(b, s, u, floor, t, keep);
        for (size_t i = 0; i < keep.size(); ++i)
            expected.emplace_back(-u[i], rows[keep[i]]);
    }
    std::sort(expected.begin(), expected.end());
    if (limit && limit < expected.size())
        expected.resize(limit);
    if (expected.size() != ids.size() || out.size() != ids.size())
        throw std::runtime_error("length");
    for (size_t i = 0; i < ids.size(); ++i) {
        const float score = -expected[i].first;
        if (ids[i] != expected[i].second || std::memcmp(&score, &out[i], sizeof(float)))
            throw std::runtime_error("ID or FP32 score");
    }
}
int main() {
    test({}, {}, {}, 0, 0);
    test({{0, 0, 1, 1}}, {-0.f}, {5}, 0, 1);
    test({{0, 0, 0, 1}, {5, 5, 1, 0}, {6, 6, 0, 5}}, {1, 1, 1}, {7, 7, 7 + (1LL << 32)}, 0, .7f);
    std::vector<Box> b{{12, 150, 90, 60}, {22, 150, 90, 60}, {138, 24, 90, 60}, {32, 82, 90, 60}};
    for (int label : {0, 1})
        for (unsigned k = 0; k < 6; ++k)
            test(b, {.95f, .88f, .76f, .60f}, {0, label, 0, 0}, .08f, .7f, k);
    for (float t : {.5f, std::nextafter(.5f, 0.f), std::nextafter(.5f, 1.f)})
        test({{0, 0, 6, 6}, {0, 0, 3, 6}}, {1, .5f}, {-7, -7}, .25f, t);
    std::mt19937 rng(8157);
    for (int round = 0; round < 1600; ++round) {
        int n = round < 6 ? 510 + round : rng() % 230;
        std::vector<Box> x;
        std::vector<float> s;
        std::vector<ID> c;
        for (int i = 0; i < n; ++i) {
            x.push_back(
                {int(rng() % 100) - 50, int(rng() % 70) - 35, int(rng() % 90), int(rng() % 100)});
            s.push_back(float(int(rng() % 35) - 2) / 32);
            c.push_back((ID(rng() % (1 + round % 18)) << 32) - 3);
        }
        test(x, s, c, float(rng() % 4) / 16, float(rng() % 101) / 100, round % 2 ? rng() % 100 : 0);
    }
    for (int n : {32767, 32768, 32769, 65538}) {
        std::vector<Box> boxes(n, {0, 0, 6, 6});
        std::vector<float> scores(n, .75f);
        std::vector<ID> labels(n, -1);
        scores.back() = 1;
        labels[n - 2] = 99;
        test(boxes, scores, labels, .1f, .7f);
        scores[0] = .01f;
        test(boxes, scores, labels, .1f, .7f, 2);
    }
    try {
        test(b, {1, 2, 3, 4}, {1}, 0, 0);
        return 2;
    } catch (const std::invalid_argument &) {
    }
    std::cout << "Class-aware linear Soft-NMS checks passed\n";
}
