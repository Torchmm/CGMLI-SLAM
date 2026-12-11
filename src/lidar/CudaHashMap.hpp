// 阅读导引：CUDA 地图设备池包装，由 HierarchicalHashMap 选择和独占；输入为主机世界坐标批次。
// 接口通过拷贝/同步返回可用主机结果；对象共享查询和显示暂存区，不支持同实例并发调用。
#pragma once
#include "HashVoxelStorage.hpp"
#include "HierarchicalHashMap.hpp"
namespace cgmli::lidar {
// impl_ 独占所有 cudaMalloc 内存，析构释放；insert 的 groups 必须来自已按根体素排序的 samples。
// query 有固定批次上限，insert 输入和节点池可扩容；points 是显示抽样，不用于地图拟合。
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
