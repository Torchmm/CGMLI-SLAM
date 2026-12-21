#pragma once
#include "PointCloud.hpp"
#include "HashVoxelMath.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace cgmli::lidar {
// Independent evidence for a stopped sensor. The caller selects two raw
// scans about one second apart and checks IMU stationarity separately.
// No pose, deskew, map or alignment is applied to either scan.
inline bool stationaryScans(const std::vector<Point>& reference,const std::vector<Point>& current) {
    using namespace hashvoxel;
    struct Cell {
        Vec mean{},normal{},sum{};
        Mat scatter{};
        double squaredError=0;
        int count=0,seen=0;
        bool plane=false;
    };
    // A fixed near field bounds work even when distant returns are abundant.
    // At 0.64 m per cell all three signed indices fit in six bits.
    std::unordered_map<int,Cell> cells;
    cells.reserve(1024);
    const auto visit=[](const std::vector<Point>& points,auto consume) {
        const size_t n=std::min<size_t>(24000,points.size());
        size_t valid=0;
        for(size_t i=0;i<n;++i) {
            const auto& p=points[i*points.size()/n];
            const Vec v{p.x,p.y,p.z};
            const double r2=dot(v,v);
            if(!(r2>=1.0&&r2<=144.0))continue;
            const auto bin=[](double x){return int(std::floor(x/.64))+32;};
            consume(bin(v.x)*4096+bin(v.y)*64+bin(v.z),v);
            ++valid;
        }
        return valid;
    };
    if(visit(reference,[&](int key,Vec v) {
        auto& c=cells[key];
        const Vec delta=v-c.mean;
        c.mean=c.mean+delta*(1.0/++c.count);
        const Vec updated=v-c.mean;
        for(int r=0;r<3;++r)for(int s=0;s<3;++s)c.scatter(r,s)+=delta[r]*updated[s];
    })<400)return false;
    size_t planes=0;
    for(auto& pair:cells) {
        auto& c=pair.second;
        if(c.count<10)continue;
        double values[3];Mat axes;
        eigen(c.scatter*(1.0/c.count),values,axes);
        // Reject linear support and mixed surfaces before seeing scan two.
        if(values[1]<.001||values[0]>.0004||values[0]>.08*values[1])continue;
        c.normal={axes(0,0),axes(1,0),axes(2,0)};
        c.plane=true;
        ++planes;
    }
    if(planes<24)return false;
    if(visit(current,[&](int key,Vec v) {
        const auto it=cells.find(key);
        if(it==cells.end()||!it->second.plane)return;
        auto& c=it->second;
        const double residual=dot(c.normal,v-c.mean);
        c.squaredError+=residual*residual;
        c.sum=c.sum+v;
        ++c.seen;
    })<400)return false;

    // One vote per patch. Missing cells and large errors count against
    // overlap. Test rank on the agreeing cells alone so a flat floor can
    // never certify a stop when the walls have moved.
    using Vector=Eigen::Matrix<double,6,1>;
    using Matrix=Eigen::Matrix<double,6,6>;
    Matrix H=Matrix::Zero();
    Vector g=Vector::Zero();
    size_t agreeing=0;
    for(const auto& pair:cells) {
        const auto& c=pair.second;
        if(c.seen<4||c.squaredError>c.seen*.035*.035)continue;
        const Vec mean=c.sum*(1.0/c.seen);
        const Vec n=c.normal,rot=cross(mean,n);
        Vector row;
        row<<n.x,n.y,n.z,rot.x,rot.y,rot.z;
        H.noalias()+=row*row.transpose();
        g+=row*dot(n,mean-c.mean);
        ++agreeing;
    }
    if(agreeing<24||agreeing*4<planes*3)return false;
    const Eigen::LDLT<Matrix> solver(H);
    if(solver.info()!=Eigen::Success||solver.vectorD().minCoeff()<.01*agreeing)return false;
    // The linearized displacement is only a veto, never a correction.
    const Vector delta=solver.solve(g);
    return delta.head<3>().norm()<.015&&delta.tail<3>().norm()<.0035;
}
}
