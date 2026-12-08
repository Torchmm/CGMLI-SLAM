#pragma once
#include "HashVoxelMath.hpp"
#include <memory>
#include <vector>
namespace cgmli::lidar {
// CUDA is the production backend. The identical growing hash/state machine also
// has a CPU reference for builds/tests without CUDA; it is never a pointer octree.
class HierarchicalHashMap {
public:
    struct Statistics {size_t nodes=0,planes=0,split=0,nonPlanar=0;int dropped=0;};
    explicit HierarchicalHashMap(hashvoxel::Options,bool useCuda);
    ~HierarchicalHashMap();
    void insert(std::vector<hashvoxel::Sample>,hashvoxel::Vec center,uint64_t stamp);
    std::vector<hashvoxel::Association> query(const std::vector<hashvoxel::Query>&) const;
    std::vector<hashvoxel::Vec> points(size_t maximum,bool planeCenters=false) const;
    Statistics statistics() const;
    bool cuda() const;
    void clear();
private:
    struct Impl;std::unique_ptr<Impl> impl_;
};
}
