// 阅读导引：分层哈希体素地图统一主机接口，隐藏 CPU 容器或 CUDA 设备池；并非指针八叉树。
// 输入点/查询/中心均在世界系米制坐标；容量是初始分配，空间保留范围由 radius 裁剪。
#pragma once
#include "HashVoxelMath.hpp"
#include <memory>
#include <vector>
namespace cgmli::lidar {
// CUDA is the production backend. The identical growing hash/state machine also
// has a CPU reference for builds/tests without CUDA; it is never a pointer octree.
// PImpl 独占存储生命周期；无内部主机互斥锁，调用者串行调度插入、查询和清空。
// query 返回与输入同序的关联值；points 为限量显示数据，不能当作完整地图测量集。
class HierarchicalHashMap {
public:
    struct Statistics {size_t nodes=0,planes=0,split=0,nonPlanar=0;int dropped=0;};
    explicit HierarchicalHashMap(hashvoxel::Options,bool useCuda);
    ~HierarchicalHashMap();
// 按值接收待插入世界样本，内部按根体素稳定分组；center 为本次局部地图裁剪中心，
// stamp 标记节点本批更新，不以存储容量限制地图历史长度。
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
