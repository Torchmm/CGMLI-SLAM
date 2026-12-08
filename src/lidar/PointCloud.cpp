#include "PointCloud.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

namespace cgmli::lidar {
namespace {
template<class T> T scalar(const uint8_t* bytes,bool bigEndian) {
    const uint16_t endianProbe=1;
    const bool nativeBigEndian=*reinterpret_cast<const uint8_t*>(&endianProbe)==0;
    T result;
    if (nativeBigEndian==bigEndian) std::memcpy(&result,bytes,sizeof(T));
    else std::reverse_copy(bytes,bytes+sizeof(T),reinterpret_cast<uint8_t*>(&result));
    return result;
}

double pointScalar(const uint8_t* point,const CloudField& field,bool bigEndian) {
    const auto data=point+field.offset;
    switch(field.datatype) {
    case 1: return scalar<int8_t>(data,bigEndian);
    case 2: return scalar<uint8_t>(data,bigEndian);
    case 3: return scalar<int16_t>(data,bigEndian);
    case 4: return scalar<uint16_t>(data,bigEndian);
    case 5: return scalar<int32_t>(data,bigEndian);
    case 6: return scalar<uint32_t>(data,bigEndian);
    case 7: return scalar<float>(data,bigEndian);
    case 8: return scalar<double>(data,bigEndian);
    default: throw std::invalid_argument("unsupported point scalar");
    }
}

struct Fields { const CloudField *x,*y,*z,*intensity,*ring,*timestamp; };

Fields pointFields(const CloudLayout& layout,const std::vector<CloudField>& fields) {
    if (fields.size()>256) throw std::invalid_argument("invalid PointCloud2 field table");
    std::map<std::string,const CloudField*> byName;
    for(const auto& f:fields) {
        if(!f.count || uint64_t(f.offset)+uint64_t(f.count)*fieldBytes(f.datatype)>layout.pointStep
            || !byName.emplace(f.name,&f).second) throw std::invalid_argument("invalid/duplicate point field");
    }
    const auto required=[&](const char* name) {
        const auto it=byName.find(name);
        if(it==byName.end()) throw std::invalid_argument(std::string("missing Robot point field: ")+name);
        if(it->second->count!=1) throw std::invalid_argument("Robot scalar point field has count != 1");
        return it->second;
    };
    Fields result{required("x"),required("y"),required("z"),required("intensity"),required("ring"),required("timestamp")};
    if(result.timestamp->datatype!=8) throw std::invalid_argument("Robot absolute point timestamp must remain FLOAT64");
    return result;
}
}

size_t fieldBytes(uint32_t datatype) {
    switch(datatype) {
    case 1: case 2: return 1;
    case 3: case 4: return 2;
    case 5: case 6: case 7: return 4;
    case 8: return 8;
    default: throw std::invalid_argument("unsupported PointField datatype");
    }
}

void validateCloudLayout(const CloudLayout& c,size_t bytes,size_t maximumPoints) {
    if(!c.height || !c.pointStep || uint64_t(c.width)*c.height>maximumPoints
        || uint64_t(c.rowStep)<uint64_t(c.width)*c.pointStep
        || uint64_t(c.rowStep)*c.height!=bytes) throw std::invalid_argument("point cloud dimensions/stride mismatch");
}

void validatePointFields(const CloudLayout& layout,const std::vector<CloudField>& fields) {
    (void)pointFields(layout,fields);
}

std::vector<Point> decodePoints(const CloudLayout& c,const std::vector<CloudField>& fields,
    const std::vector<uint8_t>& payload,int64_t scanEndNs,size_t maximumPoints,size_t& invalid) {
    validateCloudLayout(c,payload.size(),maximumPoints);
    const auto f=pointFields(c,fields);
    std::vector<Point> result;
    result.reserve(size_t(c.width)*c.height);
    invalid=0;
    constexpr double maxFloat=std::numeric_limits<float>::max();
    for(uint32_t row=0;row<c.height;++row) for(uint32_t col=0;col<c.width;++col) {
        const auto* data=payload.data()+size_t(row)*c.rowStep+size_t(col)*c.pointStep;
        const auto get=[&](const CloudField* field){return pointScalar(data,*field,c.bigEndian);};
        const double x=get(f.x),y=get(f.y),z=get(f.z),intensity=get(f.intensity),seconds=get(f.timestamp);
        if(!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(intensity) || !std::isfinite(seconds)) {
            ++invalid; continue;
        }
        const double ring=get(f.ring);
        if(!std::isfinite(ring) || ring<0 || ring>65535 || ring!=std::floor(ring))
            throw std::invalid_argument("invalid LiDAR ring");
        if(std::max({std::abs(x),std::abs(y),std::abs(z),std::abs(intensity)})>maxFloat)
            throw std::invalid_argument("point cannot be represented in float32");
        const long double ns=static_cast<long double>(seconds)*1000000000.0L;
        if(ns<0 || ns>=static_cast<long double>(std::numeric_limits<int64_t>::max()) ||
            ns-scanEndNs < -1000000000.0L || ns-scanEndNs > 2000000.0L)
            throw std::invalid_argument("point time is inconsistent with Robot last-point scan header");
        result.push_back({float(x),float(y),float(z),float(intensity),uint16_t(ring),int64_t(std::round(ns))});
    }
    return result;
}

}
