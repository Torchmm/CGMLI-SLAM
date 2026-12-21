// 阅读导引：分层哈希体素地图统一主机接口，隐藏 CPU 容器或 CUDA 设备池；并非指针八叉树。
// 输入点/查询/中心均在世界系米制坐标；按 radius 裁剪，内存压力下优先保留近处的完整根体素及后代。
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
    struct Statistics {
        size_t nodes=0,planes=0,split=0,nonPlanar=0;
        int dropped=0; // Unexpected allocation/hash failures. Pressure skips are counted separately.
        uint64_t poolBytes=0,peakPoolBytes=0,capacity=0,pressureEvents=0,skippedGroups=0,evictedNodes=0;
    };
    explicit HierarchicalHashMap(hashvoxel::Options,bool useCuda);
    ~HierarchicalHashMap();
// 按值接收待插入世界样本，内部按根体素稳定分组；center 为本次局部地图裁剪中心，
// 压力下优先接收近场的整组点，返回本次实际准入的样本点数。
    size_t insert(std::vector<hashvoxel::Sample>,hashvoxel::Vec center,uint64_t stamp);
    std::vector<hashvoxel::Association> query(const std::vector<hashvoxel::Query>&) const;
    std::vector<hashvoxel::Vec> points(size_t maximum,bool planeCenters=false) const;
    Statistics statistics() const;
    bool cuda() const;
    void clear();
private:
    struct Impl;std::unique_ptr<Impl> impl_;
};
}
