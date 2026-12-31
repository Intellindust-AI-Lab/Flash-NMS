#include "flash_ios.hpp"
#include <iostream>
#include <random>

using Rows = std::vector<std::array<float,5>>;
using flash::SliceMetric;

static std::vector<int> reference(const Rows& a,float t, SliceMetric metric) {
    std::vector<int> ids(a.size()), result;
    std::iota(ids.begin(),ids.end(),0);
    std::stable_sort(ids.begin(),ids.end(),[&](int i,int j){return a[i][4]>a[j][4];});
    bool sahi=metric==SliceMetric::SahiIoU || metric==SliceMetric::SahiIoS;
    bool ios=metric==SliceMetric::SahiIoS || metric==SliceMetric::IoS;
    const float pad=sahi?0:1;
    auto area=[&](const auto& b) { return (b[2]-b[0]+pad)*(b[3]-b[1]+pad); };
    for (int j: ids) {
        bool reject=false;
        for (int i: result) {
            const auto& x=a[i];
            const auto& y=a[j];
            float w=std::max(0.f, std::min(x[2],y[2])-std::max(x[0],y[0])+pad);
            float h=std::max(0.f, std::min(x[3],y[3])-std::max(x[1],y[1])+pad);
            float d=ios ? std::min(area(x),area(y)) :
                    (sahi ? (area(y)-w*h)+area(x) : area(x)+area(y)-w*h);
            if (!(w*h/d<t)) { reject=true; break; }
        }
        if (!reject) result.push_back(j);
    }
    return result;
}

int main() {
    auto check=[](bool ok) { if(!ok) throw std::runtime_error("slice NMS mismatch"); };
    Rows nested={{-20000,0,20000,50,.5f},{19000,0,19001,1,.5f}};
    check(flash::slice_nms(nested,1)==std::vector<int>{0});
    check(flash::slice_nms(nested,.6f,SliceMetric::IoU)==std::vector<int>({0,1}));
    check(flash::slice_nms({{30,0,31,0,1},{31,0,32,0,2}},.5f)==std::vector<int>{1});
    check(flash::slice_nms({{31.75,0,31.75,1,1},{32,0,32,1,2}},.75f)==std::vector<int>{1});
    check(flash::slice_nms({},0).empty());
    Rows zero={{2,2,2,5,1},{9000,1,9000,4,1},{7,8,20,25,.1f}};
    check(flash::slice_nms(zero,.5f,SliceMetric::SahiIoU)==std::vector<int>({0,2}));
    check(flash::slice_nms(zero,.5f,SliceMetric::SahiIoS)==std::vector<int>({0}));
    std::mt19937 rng(127);
    for(int it=0;it<100;++it) {
        Rows a;
        for (int j=0;j<it+20;++j) {
            float x=int(rng()%4000)/4.f-500, y=int(rng()%4000)/4.f-500;
            a.push_back({x,y,x+(j%20 ? rng()%800/4.f : 8000.f),y+rng()%800/4.f,float(rng()%6)});
        }
        for(auto m: {SliceMetric::IoS,SliceMetric::IoU,SliceMetric::SahiIoU,SliceMetric::SahiIoS})
            for(float t: {0.f,.1f,.4f,.5f,.6f,.85f,1.f})
                check(flash::slice_nms(a,t,m)==reference(a,t,m));
    }
    std::cout<<"Slice NMS passed\n";
}
