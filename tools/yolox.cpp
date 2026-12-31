// Decode three YOLOX-S logit maps. Emit either benchmark groups or detections.
#include "flash_batched.hpp"
#include "flash_batched_linear.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>

using Row = std::array<float, 5>;
struct Detection {
    int x, y, width, height;
    float score, objectness;
};
using Groups = std::map<int, std::vector<Detection>>;

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

template<class Emit>
void decode(const float* data, float confidence, bool discard_empty, Emit emit) {
    const float cutoff = -std::log(1.0 / double(confidence) - 1);
    for (int stride : {8, 16, 32}) {
        const int side = 640 / stride, size = side * side;
        for (int i = 0; i < size; ++i) {
            const float* p = data + i;
            if (p[4 * size] < cutoff) continue;
            int category = 0;
            for (int c = 1; c < 80; ++c)
                if (p[(5 + c) * size] > p[(5 + category) * size]) category = c;
            const float obj = sigmoid(p[4 * size]);
            const float score = sigmoid(p[(5 + category) * size]) * obj;
            if (score < confidence) continue;

            // Round centers and sizes before subtracting integer half widths.
            const int cx = int((i % side + p[0]) * stride);
            const int cy = int((i / side + p[size]) * stride);
            const int w = int(std::exp(p[2 * size]) * stride);
            const int h = int(std::exp(p[3 * size]) * stride);
            if (discard_empty && (w <= 0 || h <= 0)) continue;
            emit(category, Detection{cx - w / 2, cy - h / 2, w, h, score, obj});
        }
        data += size * 85;
    }
}

// Only the benchmark cache requires per-class vectors.
Groups decode_groups(const float* data, float confidence, bool discard_empty) {
    Groups groups;
    decode(data, confidence, discard_empty,
           [&](int category, const Detection& b) { groups[category].push_back(b); });
    return groups;
}

void pack(const Groups& groups, std::ostream& out) {
    static_assert(sizeof(Detection) == 24);
    auto put = [&](int value) { out.write(reinterpret_cast<const char*>(&value), 4); };
    put(groups.size());
    for (const auto& [category, boxes] : groups) {
        put(category);
        put(boxes.size());
        out.write(reinterpret_cast<const char*>(boxes.data()), boxes.size() * sizeof(Detection));
    }
}

template<class Box> Row row(const Box& b, float score) {
    return {float(b.x), float(b.y), float(b.x + b.width), float(b.y + b.height), score};
}

void write_detection(int category, const Row& box) {
    std::cout << category;
    for (float v : box) std::cout << ' ' << std::setprecision(9) << v;
    std::cout << '\n';
}

void detect_hard(const float* data, float confidence, float threshold) {
    std::vector<Row> rows;
    std::vector<int> labels;
    decode(data, confidence, true, [&](int category, const Detection& b) {
        rows.push_back(row(b, b.score));
        labels.push_back(category);
    });
    for (int id : flash::batched_nms(rows, labels, threshold))
        write_detection(labels[id], rows[id]);
}

void detect_linear(const float* data, float confidence, float threshold) {
    struct Rect { int x, y, width, height; };
    std::vector<Rect> boxes;
    std::vector<int> ids, labels;
    std::vector<float> scores, updated;
    decode(data, confidence, true, [&](int category, const Detection& b) {
        boxes.push_back({b.x, b.y, b.width, b.height});
        scores.push_back(b.score);
        labels.push_back(category);
    });
    flash::batched_linear(boxes, scores, labels, updated, confidence, threshold, ids);
    for (size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        write_detection(labels[id], row(boxes[id], updated[i]));
    }
}

int main(int argc, char** argv) {
    const bool caching = argc == 4 && std::string(argv[1]) == "pack";
    const bool single = (argc == 4 || argc == 5) && std::string(argv[1]) == "detect";
    const std::string mode = argc == 5 ? argv[4] : "hard";
    if ((!caching && !single) || (mode != "hard" && mode != "linear"))
        throw std::runtime_error("Use pack RAW BOX or detect SCORE IOU [hard|linear]");
    std::vector<float> buffer(8400 * 85);
    const auto bytes = buffer.size() * sizeof(float);
    if (single) {
        if (!std::cin.read(reinterpret_cast<char*>(buffer.data()), bytes))
            throw std::runtime_error("Incomplete logit tensor");
        const float confidence = std::stof(argv[2]);
        const float threshold = std::stof(argv[3]);
        if (mode == "linear")
            detect_linear(buffer.data(), confidence, threshold);
        else
            detect_hard(buffer.data(), confidence, threshold);
        return 0;
    }
    std::ifstream input(argv[2], std::ios::binary);
    std::ofstream output(argv[3], std::ios::binary);
    if (!input || !output) throw std::runtime_error("Cannot open cache");
    while (input.read(reinterpret_cast<char*>(buffer.data()), bytes))
        pack(decode_groups(buffer.data(), 0.01f, false), output);
    if (!input.eof() || input.gcount() || !output.flush())
        throw std::runtime_error("Cache I/O error");
}
