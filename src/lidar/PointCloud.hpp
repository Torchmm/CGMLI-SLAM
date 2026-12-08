#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cgmli::lidar {

struct Point {
    float x=0, y=0, z=0, intensity=0;
    uint16_t ring=0;
    int64_t timestampNs=0; // Absolute firing time in the raw LiDAR clock.
};

struct CloudField {
    std::string name;
    uint32_t offset=0, datatype=0, count=0;
};

struct CloudLayout {
    uint32_t width=0, height=0, pointStep=0, rowStep=0;
    bool bigEndian=false;
};

// Both adapters use the Hilti/RoboSense layout. A different clock convention
// must be adapted explicitly before submitting points to the frontend.
size_t fieldBytes(uint32_t datatype);
void validateCloudLayout(const CloudLayout&,size_t payloadBytes,size_t maximumPoints);
void validatePointFields(const CloudLayout&,const std::vector<CloudField>&);
std::vector<Point> decodePoints(const CloudLayout&,const std::vector<CloudField>&,
    const std::vector<uint8_t>& payload,int64_t scanEndNs,size_t maximumPoints,size_t& invalid);

}
