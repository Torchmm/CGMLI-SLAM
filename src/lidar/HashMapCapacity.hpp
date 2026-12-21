#pragma once
#include "HashVoxelStorage.hpp"
#include "HierarchicalHashMap.hpp"
#include <vector>
#include <array>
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
// Pool storage only. Input, display and solver workspaces need separate headroom.
inline uint64_t poolBytes(const hashvoxel::Options& o,bool paged=false) {
    return uint64_t(o.capacity)*(sizeof(hashvoxel::Node)+sizeof(int))+
        2*uint64_t(o.slots)*sizeof(hashvoxel::Slot)+
        (paged?hashvoxel::pageCount(o.capacity)*sizeof(hashvoxel::Node*):0);
}
inline void recordPool(HierarchicalHashMap::Statistics& stats,const hashvoxel::Options& o,
        bool paged=false,uint64_t reusedBytes=0) {
    const auto bytes=poolBytes(o,paged);
    stats.peakPoolBytes=std::max(stats.peakPoolBytes,stats.poolBytes+bytes-reusedBytes);
    stats.poolBytes=bytes;
    stats.capacity=o.capacity;
}
// The old storage remains live until the replacement has been fully rehashed.
// Bound both that peak and the incremental allocation allowed by the device.
inline hashvoxel::Options grownHashOptions(hashvoxel::Options o,uint64_t required,
        uint64_t available=std::numeric_limits<uint64_t>::max(),bool paged=false) {
    const uint64_t old=poolBytes(o,paged);
    if(old>o.poolBudgetBytes)throw std::invalid_argument("Initial LiDAR pool exceeds map_pool_budget_mib");
    if(required<=uint64_t(o.capacity))return o;
    // Preserve the same conservative admission policy on both backends.
    // The CUDA caller separately credits resident pages against available VRAM.
    const auto limit=std::min(available,o.poolBudgetBytes-old);
    if(limit<=old)return o;
    int low=o.capacity,high=int(std::min<uint64_t>(1ull<<29,std::max(required,2*uint64_t(o.capacity))));
    while(low<high) {
        auto next=o;
        next.capacity=low+(high-low+1)/2;
        next.slots=hashSlotsFor(next.capacity);
        if(poolBytes(next,paged)<=limit)low=next.capacity;
        else high=next.capacity-1;
    }
    if(low>o.capacity){o.capacity=low;o.slots=hashSlotsFor(low);}
    return o;
}

using ShellCounts=std::array<int,hashvoxel::shellCount>;
// On pressure, reserve the old nodes of each shell and then whole root groups,
// near to far. Group budgets depend on old samples: no group may survive if
// its old root was evicted. Keep ~10% slack between pressure events.
inline int admitNearby(std::vector<hashvoxel::Group>& groups,hashvoxel::Key origin,
        const ShellCounts& counts,HierarchicalHashMap::Statistics& stats,size_t& admitted) {
    using namespace hashvoxel;
    ++stats.pressureEvents;
    std::stable_sort(groups.begin(),groups.end(),[&](const Group& a,const Group& b) {
        return shell(a.root,origin)<shell(b.root,origin);
    });
    uint64_t remaining=stats.capacity;
    size_t read=0,write=0;admitted=0;
    int keep=0;
    for(;keep<shellCount;++keep) {
        if(uint64_t(counts[keep])>remaining || (keep>0 && remaining<stats.capacity/10))break;
        remaining-=counts[keep];
        while(read<groups.size() && shell(groups[read].root,origin)==keep) {
            const auto group=groups[read++];
            if(group.budget>remaining) continue;
            remaining-=group.budget;
            groups[write++]=group;
            admitted+=size_t(group.end-group.begin);
        }
    }
    for(int i=keep;i<shellCount;++i)stats.evictedNodes+=counts[i];
    stats.skippedGroups+=groups.size()-write;
    groups.resize(write);
    return keep;
}
}
