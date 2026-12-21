// 阅读导引：LiDAR 点流缓冲与虚拟帧去畸变接口；上游解码绝对发射时间，下游 LocalMap 关联地图。
// 坐标记号 T_AB 将 B 中点变到 A；W 为世界、S 为 IMU 传感器、L 为雷达。长度米、时间纳秒或秒见字段。
#pragma once

#include "PointCloud.hpp"
#include <common/Measurements.hpp>
#include <common/Parameters.hpp>
#include <deque>
#include <mutex>
#include <optional>

namespace cgmli::lidar {

// 虚拟帧起点的运动快照，按值拥有状态，不引用后端可变参数。T_WS 为 S 到 W；
// velocity 在 W 中，gyroBias/accelBias 在 IMU 测量轴中，gravityDirection 为世界中的重力扣除方向。
struct Anchor {
    uint64_t id=0;
    Time time;
    kinematics::Transformation T_WS;
    Eigen::Vector3d velocity=Eigen::Vector3d::Zero();
    Eigen::Vector3d gyroBias=Eigen::Vector3d::Zero();
    Eigen::Vector3d accelBias=Eigen::Vector3d::Zero();
    Eigen::Vector3d gravityDirection=Eigen::Vector3d::UnitZ();
};

// 帧覆盖 IMU 时钟 [anchor.time,end)；raw 按雷达绝对时间非降排列。
// offsetNs 的符号是 t_IMU = timestampNs + offsetNs，raw 本身不被改成 IMU 时钟。
struct VirtualFrame {
    Anchor anchor;
    Time end;
    int64_t offsetNs=0;
    std::vector<Point> raw;
};

using PointBiasJacobian=Eigen::Matrix<double,3,6>; // World XYZ by [gyro, accelerometer] bias.
// 每点的 R_WS 为发射时 S 到 W 旋转；pointVelocityWorld 是离散积分模型对发射时间的导数，
// 包含旋转扫动与平移，用于时间偏移的一阶线性化，而非单纯平台线速度。
struct PointTimeMotion {
    Eigen::Matrix3d R_WS;
    Eigen::Vector3d pointVelocityWorld;
};

// Production uses CUDA when built; the independent CPU integrator is a reference.
// Output points are expressed in L at the anchor time. Raw
// firing times, intensity and ring survive for matching and future factors.
// 去畸变结果在锚点雷达系 L0；T_SL 把瞬时雷达点送至 IMU 系。
// 可选 biasJacobians 是世界点对 [陀螺偏置,加计偏置] 的 3×6 导数，不随输出点转回 L0。
// 失败返回 false；实现先在局部容器构造，成功才替换调用者输出。IMU 必须夹住完整帧且满足采样间隙限制。
bool deskew(const VirtualFrame&,const ImuMeasurementDeque&,const ImuParameters&,
    const kinematics::Transformation& T_SL,std::vector<Point>& output,
    std::vector<PointBiasJacobian>* biasJacobians=nullptr,std::vector<PointTimeMotion>* timeMotion=nullptr);
bool deskewReference(const VirtualFrame&,const ImuMeasurementDeque&,const ImuParameters&,
    const kinematics::Transformation& T_SL,std::vector<Point>& output,
    std::vector<PointBiasJacobian>* biasJacobians=nullptr,std::vector<PointTimeMotion>* timeMotion=nullptr);

enum class FrameStatus { Deskewed, NoPoints, IncompleteCloud, MissingImu };
const char* statusName(FrameStatus);

struct Statistics {
    size_t scans=0, outOfOrderScans=0, latePoints=0, overflowPoints=0;
};

// 并发边界：submitScan 与输出线程 take/statistics 共用 mutex_；take 由融合单写者按递增区间调用。
// 缓冲只拥有点与覆盖元数据，不做 IMU 积分；take 成功消费或过期丢弃后不能重新取同一区间。
class Frontend {
public:
    explicit Frontend(const LidarParameters&);
    // Sensor producers may submit concurrently with the output worker.
    bool submitScan(int64_t scanEndNs,std::vector<Point> points);
    // The fusion writer consumes monotonically ordered half-open intervals.
    // nullopt keeps an interval pending while its scan tail is still arriving.
    std::optional<std::vector<Point>> take(const Time& begin,const Time& end,bool expire,FrameStatus& status);
    Statistics statistics() const;

private:
    const int64_t offsetNs_;
    const size_t capacity_;
    mutable std::mutex mutex_;
// ring_ 按原始雷达时间排序；gaps_ 记录扫描间缺测区间。watermark_ 是已到达的时间尾部，
// lastHeader_ 检查扫描头严格递增，lostBefore_ 记录容量溢出等造成的不可恢复前缀。
// consumedBefore_ 阻止迟到点回流；所有这些成员及统计在同一互斥量下访问。
    std::vector<Point> ring_;
    size_t ringHead_=0;
    std::deque<std::pair<int64_t,int64_t>> gaps_;
    std::optional<int64_t> lastHeader_, watermark_, lostBefore_;
    int64_t consumedBefore_=0;
    Statistics stats_;
};

}
