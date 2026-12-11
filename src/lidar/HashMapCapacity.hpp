// 阅读导引：CPU/CUDA 共用主机容量规划，不参与几何保留策略；地图节点不足前先增长，超整数索引范围抛异常。
#pragma once
// Host-side sizing only. Counts are storage allocations, never map-retention limits.
#include "HashVoxelMath.hpp"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
namespace cgmli::lidar::detail {
// 槽数取不小于2·capacity的2次幂，配合 hash & (slots-1) 线性探测，预留至少一半空槽。
inline int hashSlotsFor(size_t capacity) {
    const size_t largest=static_cast<size_t>(std::numeric_limits<int>::max());
    if(capacity>largest/2)throw std::length_error("LiDAR map hash index exceeds integer address space");
    size_t slots=1;
    while(slots<2*capacity) {
        if(slots>largest/2)throw std::length_error("LiDAR map hash index exceeds integer address space");
        slots*=2;
    }
    return static_cast<int>(slots);
}
// required 未超现容量则原样返回；否则取 required 与旧容量两倍较大值，再计算匹配槽数。
// 返回新的 Options，调用方负责申请/迁移成功后才替换活动存储。
inline hashvoxel::Options grownHashOptions(hashvoxel::Options options,uint64_t required) {
    if(required<=static_cast<uint64_t>(options.capacity))return options;
    const uint64_t capacity=std::max(required,2*static_cast<uint64_t>(options.capacity));
    options.slots=hashSlotsFor(static_cast<size_t>(capacity));
    options.capacity=static_cast<int>(capacity);return options;
}
}
