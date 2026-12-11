/*
 * 中文阅读导引：BodyImuFactor.hpp
 * 机体状态到既有传感器 IMU 预积分的适配层，输入为两端 T_WB 与 [v_W,bg_S,ba_S]。
 * 固定 T_BS 将机体原点变到 IMU 原点，并用世界角速度叉乘杠杆臂修正速度；偏置保持传感器系。
 * 冻结预积分与白化矩阵在一次求解内不变，完整采样间隔可增量复用，图像时间的最后部分间隔须重建。
 * 15 维物理误差按位置、旋转、速度、陀螺偏置、加计偏置排列，诊断 NIS 为白化残差平方范数。
 */
#pragma once

#include <backend/BackendTypes.hpp>
#include <backend/GpuRetainedFactors.hpp>
#include <common/Parameters.hpp>
#include <common/Measurements.hpp>

namespace cgmli { namespace ceres { struct ImuStationarityStatistics; } namespace factor {
struct BodyImuDiagnostics {
    Eigen::Matrix<double,15,1> physical=Eigen::Matrix<double,15,1>::Zero();
    double nis=0,deltaGyroBias=0,deltaAccelBias=0,duration=0;
    Eigen::Matrix<double,6,1> referenceBias=Eigen::Matrix<double,6,1>::Zero();
    Eigen::Matrix<double,15,15> covariance=Eigen::Matrix<double,15,15>::Zero();
};
/// Read-only diagnostics; physical ordering is p, 2*quaternion-vector, v, bg, ba.
bool diagnoseBodyImu(const ::ceres::CostFunction&,double const* const*,BodyImuDiagnostics&);
/// Export the frozen measurement and whitening used by the native cost.
bool exportFrozenImu(const ::ceres::CostFunction&,backend::detail::FrozenImuData&);
struct BodyImuJacobianCheck {
    size_t columns=0,failedColumns=0;
    double maxScaledError=0,maxAbsoluteError=0;
    int worstBlock=-1,worstColumn=-1;
};
/// Central differences of the SAME immutable factor at actual accepted values.
/// Poses use the backend left-SE3 tangent, SB uses [v,bg,ba]. This validates
/// Gravity uses its 2D sphere tangent when enabled. This validates derivatives,
/// not IMU noise calibration or the physical measurement model.
bool checkBodyImuJacobians(const ::ceres::CostFunction&,double const* const*,BodyImuJacobianCheck&);
/// Physical samples must bracket the interval, increase strictly and have no gap
/// exceeding the configured bound inside that interval. Earlier cached gaps do not
/// invalidate an unrelated later integration interval.
bool validImuInterval(const ImuMeasurementDeque&,const Time&,const Time&,std::string&,double maximumGapSeconds=0.05);
Eigen::Vector3d gyroAt(const ImuMeasurementDeque&,const Time&);
/// Retain the stationary interval plus an IMU endpoint margin while waiting to start.
double startupImuHistorySeconds(const ImuParameters&);
/// IMU-only stationary candidate: gravity alignment, zero velocity and mean gyro
/// bias. Requires two seconds plus overlapping subwindow consistency by default.
/// Constant acceleration/velocity can still pass these IMU-only statistics;
/// the caller is responsible for using a genuinely stationary startup segment.
/// Failure leaves pose and speed/bias unchanged.
bool initializeImu(const ImuMeasurementDeque&,const ImuParameters&,const Time&,
    kinematics::Transformation&,SpeedAndBias&,std::string&,ceres::ImuStationarityStatistics* statistics=nullptr);
/// Safe sensor-S prediction in the fixed estimator/map frame. The 15D covariance
/// and transition are conditional on the supplied direction; the backend's joint
/// IMU factors carry the additional gravity-state cross information.
bool propagateImu(const ImuMeasurementDeque&,const ImuParameters&,
    kinematics::Transformation&,SpeedAndBias&,const Time&,const Time&,
    Eigen::Matrix<double,15,15>* covariance=nullptr,Eigen::Matrix<double,15,15>* jacobian=nullptr,
    const Eigen::Vector3d& gravityDirection=Eigen::Vector3d::UnitZ());
/// Native body-B cost with [pose(7), SB(9), pose(7), SB(9)] layout, followed by
/// one unit direction(3 ambient, 2 tangent) if estimate_gravity_direction is on. The existing
/// sensor-S IMU equations are reused with pose, velocity lever arm and bias chain
/// derivatives. Preintegration/whitening are fixed before sharing the cost.
std::shared_ptr<::ceres::CostFunction> makeBodyImuFactor(const ImuMeasurementDeque&,
    const ImuParameters&,const backend::StateEstimate&,const backend::StateEstimate&);
/// Production graph record, including bounded raw samples for SECOND_NEW replay.
backend::FactorRecord makeBodyImuRecord(const ImuMeasurementDeque&,const ImuParameters&,
    const backend::StateEstimate&,const backend::StateEstimate&,double maximumDuration=10.0);
/// One duration policy for optimization, refits, Schur selection and fallback.
void configureBodyImuDuration(backend::FactorRecord&,double maximumDuration,
    const backend::StateEstimate&,const backend::StateEstimate&);
/// Replace only a live native cost at a solve boundary. Shared old costs and
/// historical priors remain immutable; returns false when no refresh is needed.
bool bodyImuNeedsRefresh(const ::ceres::CostFunction&,const SpeedAndBias&,double gyroThreshold,double accelThreshold);
/// Concatenate two adjacent native records, deduplicating their shared bracket
/// samples. Reintegrate once at the accepted left state. The caller must REMOVE
/// both original factors without marginalizing them; the new edge replaces them.
bool mergeBodyImuRecords(const backend::FactorRecord&,const backend::FactorRecord&,
    const backend::StateEstimate&,const backend::StateEstimate&,size_t sampleLimit,
    backend::FactorRecord&,std::string&,double maximumDuration=10.0,bool incremental=true);
} }
