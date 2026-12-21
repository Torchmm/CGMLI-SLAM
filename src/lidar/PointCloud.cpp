// 阅读导引：校验通用 PointCloud2 式二进制布局并解码 Hilti/RoboSense 绝对点时间；不负责排序、外参或去畸变。
// 先验证所有偏移/步长，再逐点读取；避免把未对齐字节地址直接转换成数值指针。
#include "PointCloud.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

namespace cgmli::lidar {
namespace {
// 用 memcpy 或反向字节复制读取标量，支持源端序与主机不同，也不要求字段地址满足 T 对齐。
template<class T> T scalar(const uint8_t* bytes,bool bigEndian) {
    const uint16_t endianProbe=1;
    const bool nativeBigEndian=*reinterpret_cast<const uint8_t*>(&endianProbe)==0;
    T result;
    if (nativeBigEndian==bigEndian) std::memcpy(&result,bytes,sizeof(T));
    else std::reverse_copy(bytes,bytes+sizeof(T),reinterpret_cast<uint8_t*>(&result));
    return result;
}

double pointScalar(const uint8_t* point,const CloudField& field,bool bigEndian)
{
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

// 先验证字段个数、非零 count、字段尾部不超 pointStep 且名称不重复；
// 再取六个必需标量并强制绝对 timestamp 为 FLOAT64，防止大纪元时间被 float32 丢精度。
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

// 以 uint64_t 乘积核对尺寸与字节数，rowStep 可大于 width·pointStep，但载荷必须恰好覆盖全部行。
void validateCloudLayout(const CloudLayout& c,size_t bytes,size_t maximumPoints) {
    if(!c.height || !c.pointStep || uint64_t(c.width)*c.height>maximumPoints
        || uint64_t(c.rowStep)<uint64_t(c.width)*c.pointStep
        || uint64_t(c.rowStep)*c.height!=bytes) throw std::invalid_argument("point cloud dimensions/stride mismatch");
}

void validatePointFields(const CloudLayout& layout,const std::vector<CloudField>& fields) {
    (void)pointFields(layout,fields);
}

// 逐行按 rowStep/pointStep 定位；非有限 XYZ/强度/时间计入 invalid 并跳过。
// ring 必须为0..65535整数、值必须可装入float；其他违反契约的输入以异常结束整个解码。
std::vector<Point> decodePoints(const CloudLayout& c,const std::vector<CloudField>& fields,
    const std::vector<uint8_t>& payload,int64_t scanEndNs,size_t maximumPoints,size_t& invalid) {
    validateCloudLayout(c,payload.size(),maximumPoints);
    const auto f=pointFields(c,fields);
    std::vector<Point> result;
    result.reserve(size_t(c.width)*c.height);
    invalid=0;
    constexpr double maxFloat=std::numeric_limits<float>::max();
    const uint16_t endianProbe=1;
    const bool nativeBigEndian=*reinterpret_cast<const uint8_t*>(&endianProbe)==0;
    const bool fastStandard = (nativeBigEndian == c.bigEndian)
        && f.x->datatype == 7 && f.y->datatype == 7 && f.z->datatype == 7
        && f.intensity->datatype == 7 && f.ring->datatype == 4 && f.timestamp->datatype == 8;
    if (fastStandard) {
        const uint32_t ox = f.x->offset, oy = f.y->offset, oz = f.z->offset, oi = f.intensity->offset;
        const uint32_t oring = f.ring->offset, ots = f.timestamp->offset;
        for (uint32_t row = 0; row < c.height; ++row) {
            const uint8_t* rowPtr = payload.data() + size_t(row) * c.rowStep;
            for (uint32_t col = 0; col < c.width; ++col) {
                const uint8_t* data = rowPtr + size_t(col) * c.pointStep;
                float x, y, z, intensity;
                uint16_t ring;
                double seconds;
                std::memcpy(&x, data + ox, 4);
                std::memcpy(&y, data + oy, 4);
                std::memcpy(&z, data + oz, 4);
                std::memcpy(&intensity, data + oi, 4);
                std::memcpy(&ring, data + oring, 2);
                std::memcpy(&seconds, data + ots, 8);
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(intensity) || !std::isfinite(seconds)) {
                    ++invalid; continue;
                }
                const long double ns = static_cast<long double>(seconds) * 1000000000.0L;
                if (ns < 0 || ns >= static_cast<long double>(std::numeric_limits<int64_t>::max()) ||
                    ns - scanEndNs < -1000000000.0L || ns - scanEndNs > 2000000.0L)
                    throw std::invalid_argument("point time is inconsistent with Robot last-point scan header");
                result.push_back({x, y, z, intensity, ring, int64_t(std::round(ns))});
            }
        }
        return result;
    }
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
// 绝对秒先用 long double 乘1e9并检查有符号64位范围，再四舍五入到纳秒。
// 点时刻允许在扫描末头前1秒至后2毫秒范围；这是驱动布局契约，不是帧内相对时间。
        const long double ns=static_cast<long double>(seconds)*1000000000.0L;
        if(ns<0 || ns>=static_cast<long double>(std::numeric_limits<int64_t>::max()) ||
            ns-scanEndNs < -1000000000.0L || ns-scanEndNs > 2000000.0L)
            throw std::invalid_argument("point time is inconsistent with Robot last-point scan header");
        result.push_back({float(x),float(y),float(z),float(intensity),uint16_t(ring),int64_t(std::round(ns))});
    }
    return result;
}

}
