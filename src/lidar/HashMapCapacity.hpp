#pragma once
// Host-side sizing only. Counts are storage allocations, never map-retention limits.
#include "HashVoxelMath.hpp"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
namespace cgmli::lidar::detail {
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
inline hashvoxel::Options grownHashOptions(hashvoxel::Options options,uint64_t required) {
    if(required<=static_cast<uint64_t>(options.capacity))return options;
    const uint64_t capacity=std::max(required,2*static_cast<uint64_t>(options.capacity));
    options.slots=hashSlotsFor(static_cast<size_t>(capacity));
    options.capacity=static_cast<int>(capacity);return options;
}
}
