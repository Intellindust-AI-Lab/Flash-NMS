#include "flash_linear.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct Rect {
    int x, y, width, height;
};

// Brute force in input order. Use wide arithmetic and round Jaccard distance
// to FP32 before converting it to overlap, as in OpenCV's integer Rect path.
float overlap(const Rect& a, const Rect& b) {
    const long long areas = 1LL * a.width * a.height + 1LL * b.width * b.height;
    if (!areas) return 1.f;
    const int w = std::min(a.x + a.width, b.x + b.width) - std::max(a.x, b.x);
    const int h = std::min(a.y + a.height, b.y + b.height) - std::max(a.y, b.y);
    const long long inter = 1LL * std::max(w, 0) * std::max(h, 0);
    const float distance = float(1. - double(inter) / (areas - inter));
    return 1.f - distance;
}

int cases = 0;

void check(const std::vector<Rect>& boxes, const std::vector<float>& scores,
           float floor, float threshold, size_t top_k = 0) {
    ++cases;
    // Nonempty outputs also check the empty-input and reuse contracts.
    std::vector<int> ids{-1};
    std::vector<float> out{-1.f};
    flash::linear(boxes, scores, out, floor, threshold, ids, top_k);
    auto live = scores;
    size_t count = 0;
    while (!top_k || count < top_k) {
        int best = -1;
        for (int i = 0; i < int(live.size()); ++i)
            if (live[i] >= floor && (best < 0 || live[i] > live[best])) best = i;
        if (best < 0) break;
        if (count >= ids.size() || count >= out.size() || best != ids[count] ||
            std::memcmp(&out[count], &live[best], sizeof(float)) != 0)
            throw std::runtime_error("ID or score mismatch in case " + std::to_string(cases) +
                                     " at rank " + std::to_string(count));
        ++count;
        live[best] = -1.f;
        for (size_t i = 0; i < live.size(); ++i) {
            if (live[i] < floor) continue;
            const float u = overlap(boxes[best], boxes[i]);
            if (u > threshold) live[i] *= 1.f - u;
        }
    }
    if (ids.size() != count || out.size() != count)
        throw std::runtime_error("Length mismatch in case " + std::to_string(cases));
}

int main() {
    check({}, {}, 0, .7f);
    check({{0, 0, 4, 4}}, {.25f}, .25f, .5f);
    check({{0, 0, 4, 4}}, {.25f}, .5f, .5f);
    // At IoU 0.5, crossing the threshold also creates a score tie at the floor.
    const std::vector<Rect> edge{{0, 0, 3, 2}, {1, 0, 3, 2}, {7, 0, 3, 2}};
    for (float t : {std::nextafter(.5f, 0.f), .5f, std::nextafter(.5f, 1.f)})
        for (float f : {std::nextafter(.25f, 0.f), .25f, std::nextafter(.25f, 1.f)})
            check(edge, {1.f, .5f, .25f}, f, t);
    check(edge, {-0.f, 0.f, -0.f}, 0.f, .5f);
    check({{0, 0, 1, 1}, {0, 0, 1, 1}}, {.8f, .7f}, 0.f, .65f);
    // Place nested boxes at opposite edges of the projected search window.
    for (int width : {65, 70}) {
        std::vector<Rect> nested;
        for (int x = -256; x < 256; x += 5) {
            nested.push_back({x, 0, width, 1});
            nested.push_back({x, 0, 100, 1});
            nested.push_back({x + width - 100, 0, 100, 1});
        }
        const float t = float(width) / 100.f;
        for (float threshold : {std::nextafter(t, 0.f), t, std::nextafter(t, 1.f)})
            check(nested, std::vector<float>(nested.size(), .9f), 0.f, threshold);
    }
    // No count threshold. Changing geometry changes the peak grid, while
    // each complete score trace must match exhaustive linear decay.
    for (int stride : {0, 18, 2048, 76000}) {
        std::vector<Rect> b;
        std::vector<float> scores;
        for (int i=0; i<73; ++i) {
            b.push_back({(i/4-9)*stride+i%4, -10, i%11 ? 96 : 0, 48});
            scores.push_back(float(80-i)/80.f);
        }
        for (float t : {0.f, 0.0001f, 0.22f, 0.7f, 0.95f, 1.f}) {
            check(b, scores, 0.f, t);
            check(b, scores, 0.08f, t, 17);
        }
    }
    std::mt19937 rng(633);
    for (int n : {15, 16, 31, 32, 71, 72, 159, 160, 255, 256, 257, 319, 320, 1024, 1025, 8400}) {
        for (int layout = 0; layout < 6; ++layout) {
            std::vector<Rect> boxes;
            std::vector<float> scores;
            for (int i = 0; i < n; ++i) {
                int x = int(rng() % 1600) - 800, y = int(rng() % 900) - 450;
                const int offset = 7680 * (i % 600);
                Rect r{x, y, int(rng() % 160 + 1), int(rng() % 220 + 1)};
                if (layout == 1) r = {x % 12, y % 15, 95 + i % 10, 160 + i % 7};
                if (layout == 2) r = {offset + x, offset + y, 0, i % 19};
                if (layout == 3) r = {i * 704 - 100000, y, 17, 27}; // Ring collisions.
                if (layout == 4) r = {x, y, 32000, 32000}; // Wide windows wrap the ring.
                if (layout == 5) r = {x + offset, y + offset, i % 17, i % 101};
                boxes.push_back(r);
                scores.push_back(float(1 + rng() % 32) / 32.f);
            }
            check(boxes, scores, .01f, .65f);
            if (n == 8400) continue;
            check(boxes, scores, 0, 1.f, n + 1);
            check(boxes, scores, .08f, .70f, 100);
            check(boxes, scores, .5f, .3f, 1);
        }
    }
    for (int i = 0; i < 500; ++i) {
        std::vector<Rect> boxes(rng() % 240);
        std::vector<float> scores;
        for (auto& r : boxes) {
            r = {int(rng() % 180) - 90, int(rng() % 180) - 90,
                 int(rng() % 150), int(rng() % 150)};
            scores.push_back(float(int(rng() % 32) - 2) / 32.f);
        }
        const float floor = float(rng() % 8) / 16.f;
        const float threshold = float(rng() % 101) / 100.f;
        check(boxes, scores, floor, threshold, rng() % 200);
    }
    std::cout << cases << " Linear Soft-NMS cases passed\n";
}
