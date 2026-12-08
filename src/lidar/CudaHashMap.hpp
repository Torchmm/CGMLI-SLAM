#pragma once
#include "HashVoxelStorage.hpp"
#include "HierarchicalHashMap.hpp"
namespace cgmli::lidar {
class CudaHashMap {
public:
    explicit CudaHashMap(hashvoxel::Options);
    ~CudaHashMap();
    void insert(const std::vector<hashvoxel::Sample>&,const std::vector<hashvoxel::Group>&,hashvoxel::Vec,uint64_t);
    std::vector<hashvoxel::Association> query(const std::vector<hashvoxel::Query>&) const;
    std::vector<hashvoxel::Vec> points(size_t,bool) const;
    HierarchicalHashMap::Statistics statistics() const;
    void clear();
private:
    struct Impl;Impl* impl_;
};
}
