// 阅读导引：独立于 ROS 消息类型的点云布局及解码契约，上游适配器填布局/字段/载荷，下游 Frontend 消费 Point。
// 原始 XYZ 属于发射时雷达系、单位米；timestampNs 始终是原始雷达时钟绝对发射时刻。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cgmli::lidar {

// 几何采用 float，强度保留传感器值、ring 为无符号通道号；去畸变后 XYZ 改为锚点系，
// 其余字段保留原始测量身份，时间偏移只能由后续明确加上，不能从扫描头猜点时间。
struct Point {
    float x=0, y=0, z=0, intensity=0;
    uint16_t ring=0;
    int64_t timestampNs=0; // Absolute firing time in the raw LiDAR clock.
};

struct CloudField {
    std::string name;
    uint32_t offset=0, datatype=0, count=0;
};

// 二维载荷布局：pointStep 为点字节步长，rowStep 为行字节步长，支持行尾填充与端序转换。
struct CloudLayout {
    uint32_t width=0, height=0, pointStep=0, rowStep=0;
    bool bigEndian=false;
};

// Both adapters use the Hilti/RoboSense layout. A different clock convention
// must be adapted explicitly before submitting points to the frontend.
size_t fieldBytes(uint32_t datatype);
void validateCloudLayout(const CloudLayout&,size_t payloadBytes,size_t maximumPoints);
void validatePointFields(const CloudLayout&,const std::vector<CloudField>&);
// 字段必须包含 x/y/z/intensity/ring/timestamp 标量，timestamp 必须 FLOAT64 秒。
// scanEndNs 是末点扫描头；invalid 由函数置零并累计非有限点，结构/时间/ring 错误则抛异常。
std::vector<Point> decodePoints(const CloudLayout&,const std::vector<CloudField>&,
    const std::vector<uint8_t>& payload,int64_t scanEndNs,size_t maximumPoints,size_t& invalid);

}
