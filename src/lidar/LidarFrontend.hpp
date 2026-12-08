#pragma once

#include "PointCloud.hpp"
#include <common/Measurements.hpp>
#include <common/Parameters.hpp>
#include <deque>
#include <mutex>
#include <optional>

namespace cgmli::lidar {

struct Anchor {
    uint64_t id=0;
    Time time;
    kinematics::Transformation T_WS;
    Eigen::Vector3d velocity=Eigen::Vector3d::Zero();
    Eigen::Vector3d gyroBias=Eigen::Vector3d::Zero();
    Eigen::Vector3d accelBias=Eigen::Vector3d::Zero();
    Eigen::Vector3d gravityDirection=Eigen::Vector3d::UnitZ();
};

struct VirtualFrame {
    Anchor anchor;
    Time end;
    int64_t offsetNs=0;
    std::vector<Point> raw;
};

using PointBiasJacobian=Eigen::Matrix<double,3,6>; // World XYZ by [gyro, accelerometer] bias.
struct PointTimeMotion {
    Eigen::Matrix3d R_WS;
    Eigen::Vector3d pointVelocityWorld;
};

// Production uses CUDA when built; the independent CPU integrator is a reference.
// Output points are expressed in L at the anchor time. Raw
// firing times, intensity and ring survive for matching and future factors.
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
    std::deque<Point> ring_;
    std::deque<std::pair<int64_t,int64_t>> gaps_;
    std::optional<int64_t> lastHeader_, watermark_, lostBefore_;
    int64_t consumedBefore_=0;
    Statistics stats_;
};

}
