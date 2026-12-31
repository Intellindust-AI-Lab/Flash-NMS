#include "flash_nms.hpp"
#include "flash_rotated.hpp"
#include <iostream>
#include <random>

using Pixel = std::array<float, 5>;
using flash::RotatedRow;

template<class Row, class Hit>
static std::vector<int> greedy(const std::vector<Row>& a, Hit hit) {
    std::vector<int> result;
    for (int i = 0; i < int(a.size()); ++i) {
        if (std::none_of(result.begin(), result.end(),
                         [&](int j) { return hit(a[j], a[i]); }))
            result.push_back(i);
    }
    return result;
}

static void check(bool ok) {
    if (!ok) throw std::runtime_error("Application NMS mismatch");
}

int main() {
    // Inclusive widths 5 and 2, equality at 0.4 keeps both.
    std::vector<Pixel> edge{{0,0,4,0,1}, {0,0,1,0,.8f}, {0,0,2,0,.7f}};
    check(flash::nms<float,false,true>(edge,.4f) == std::vector<int>({0,1}));
    std::mt19937 rng(1729);
    for (int t = 0; t < 60; ++t) {
        std::vector<Pixel> a;
        std::vector<RotatedRow> b;
        for (int i = 0; i < t*8; ++i) {
            float x = int(rng()%8000)/4.f-1000, y = int(rng()%2000)/4.f-250;
            float w = i%51 ? rng()%400 : 30000, h = rng()%300;
            float score = 1.f - int(i/4)*.001f;
            a.push_back({x,y,x+w,y+h,score});
            b.push_back({x,y,w+1,h+1,float(rng()%360),score});
        }
        for (float threshold : {.3f,.4f,.5f,.9f}) {
            auto hit = [&](const Pixel& u, const Pixel& v) {
                auto area = [](const auto& z) { return (z[2]-z[0]+1)*(z[3]-z[1]+1); };
                float w = std::min(u[2],v[2])-std::max(u[0],v[0])+1;
                float h = std::min(u[3],v[3])-std::max(u[1],v[1])+1;
                return w>0 && h>0 && w*h/(area(u)+area(v)-w*h)>threshold;
            };
            check(flash::nms<float,false,true>(a,threshold) == greedy(a,hit));
        }
        // This predicate admits the full circumdisk intersection region.
        // The index must not miss any pair in that superset of OBB hits.
        auto intersect = [](const RotatedRow& u, const RotatedRow& v) {
            double dx = double(u[0])-v[0], dy = double(u[1])-v[1];
            return std::hypot(dx,dy) <= .5*(std::hypot(double(u[2]),u[3])+
                                             std::hypot(double(v[2]),v[3]));
        };
        check(flash::rotated_presorted(b,intersect) == greedy(b,intersect));
    }
    std::cout << "Pixel and rotated NMS passed\n";
}
