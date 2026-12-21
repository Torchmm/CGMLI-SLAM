// 阅读导引：固定滞后流水线的 LiDAR 地图门面；prepare 只对已退休地图关联，pending 冻结待退休几何，commit 才插入。
// W 为世界、B 为机体、L 为雷达；T_BL 把 L 变到 B，点坐标米、dt/offsetSeconds 秒。
#pragma once

#include "LidarFrontend.hpp"
#include "HierarchicalHashMap.hpp"
#include <backend/BackendTypes.hpp>
#include <array>

namespace cgmli::lidar {

// The translation block uses only whitened world normals. This avoids
// mixing units or declaring a long rotational lever arm to be an axial cue.
struct TranslationSupport {
    Eigen::Vector3d axis=Eigen::Vector3d::Zero();
    double ratio=0;
    bool weak() const { return ratio<.05; }
    double huberScale(const Eigen::Vector3d& normal,double visualConfidence) const;
};
TranslationSupport translationSupport(const Eigen::Matrix3d& information);

// 按值保存一次去畸变/关联所用标定；offsetSeconds 满足 IMU 时间=雷达时间+offset。
struct Calibration {
    kinematics::Transformation T_BL;
    double offsetSeconds=0;
};

// 冻结的一条点面对应：normal/center 属于 W，pointInBody 为剥离种子速度和重力后的 B 中点。
// biasJacobian 在锚点 B 中，以 referenceBias 为线性化点；dt 为该点到锚点的秒差。
// invSigma 将米制有符号距离白化，gravity 是正的幅值，gravityDirection 为世界扣除方向。
struct PlaneMatch {
    Point raw;
    Eigen::Vector3d pointInBody, normal, center;
    PointBiasJacobian biasJacobian=PointBiasJacobian::Zero();
    Eigen::Matrix<double,6,1> referenceBias=Eigen::Matrix<double,6,1>::Zero();
    double dt=0, invSigma=0, gravity=0;
// 在线标定一阶缓存：bodyRotation 将发射时 B 的外参点变化映至锚点 B；
// referencePointBody 为参考外参作用的原始点，timeDerivativeBody 已剥离可单独优化的速度/重力贡献。
    struct CalibrationMotion {
        Eigen::Matrix3d bodyRotation;
        Eigen::Vector3d referencePointBody, timeDerivativeBody;
        double referenceOffset;
    };
    std::optional<CalibrationMotion> calibrationMotion;
    bool estimateGravity=false;
    Eigen::Vector3d gravityDirection=Eigen::Vector3d::UnitZ();
    Eigen::Vector3d worldPoint(const kinematics::Transformation&, const SpeedAndBias&,
        const Calibration* calibration=nullptr,const Eigen::Vector3d* direction=nullptr) const;
    double residual(const kinematics::Transformation&,const SpeedAndBias&,const Calibration* calibration=nullptr,
        const Eigen::Vector3d* direction=nullptr) const;
};

std::shared_ptr<::ceres::CostFunction> pointPlaneCost(const PlaneMatch&);

struct AssociationDebug {
    Eigen::Vector3d point, center, normal;
    std::array<int,3> voxel{};
    size_t support=0;
    double admissionNis=0;
    std::optional<size_t> matchIndex; ///< Empty if the point-to-plane admission gate rejected this query.
};

struct ScanDebug {
    Eigen::Vector3d origin=Eigen::Vector3d::Zero();
    std::vector<Eigen::Vector3f> points;
    std::vector<AssociationDebug> associations;
};

struct BootstrapSupport {
    int64_t beginNs=0,endNs=0;
    bool stationary=false;
    Eigen::Vector3d meanAccel=Eigen::Vector3d::Zero(),meanGyro=Eigen::Vector3d::Zero();
    std::string reason;
};

// prepare 的值类型结果，cloud 在锚点 L 中；cloudCovariance/cloudMotion 与 cloud 严格同索引。
// matches 固定对应供求解，seed/calibration 记录去畸变线性化点；debug 只供显示而不进入优化。
struct MapUpdate {
    // Deskew derivatives in the seed world frame, before the body lever-arm
    // correction. Only tracked clouds with enough matches retain this cache.
    using BiasJacobian=Eigen::Matrix<float,3,6>;
    std::vector<BiasJacobian> cloudBias;
    int64_t rawBeginNs=0;
    std::vector<Point> cloud;
    std::vector<Eigen::Matrix3f> cloudCovariance;
    struct PointCalibrationMotion {
        Eigen::Vector3f raw,velocityInAnchor;
        Eigen::Matrix3f rotationInAnchor;
    };
    std::vector<PointCalibrationMotion> cloudMotion;
    std::vector<PlaneMatch> matches;
    size_t rank=0;
    bool bootstrap=false;
    BootstrapSupport bootstrapSupport;
    Calibration calibration;
    backend::StateEstimate seed;
    double maximumRange=0,maximumDt=0,minimumInformation=0;
    TranslationSupport translation;
    std::optional<ScanDebug> debug;
};

// No factors, IMU samples, raw scan, or rematching capability. This bounded value
// waits for retirement; only the frozen outgoing state may place its geometry.
// 退休前的有界几何包：移动拥有点、协方差和一阶标定运动，不再拥有原扫描/IMU/可求值匹配。
// qualityPassed 是接受状态下的质量快照；factorIds/informationRows 供流水线维护幸存因子质量。
struct PendingMapCommit {
    struct Wall { double radius=0, scatter=0; } wall;
    std::vector<MapUpdate::BiasJacobian> cloudBias;
    int64_t rawBeginNs=0;
    std::vector<Point> cloud;
    std::vector<Eigen::Matrix3f> covariance;
    std::vector<MapUpdate::PointCalibrationMotion> cloudMotion;
    Calibration calibration;
    backend::StateEstimate seed;
    size_t rank=0,admitted=0,survivors=0;
    bool bootstrap=false,qualityPassed=false,visualSupport=false;
    TranslationSupport translation;
    BootstrapSupport bootstrapSupport;
    double maximumRange=0,maximumDt=0;
    std::vector<backend::FactorId> factorIds;
    std::vector<Eigen::Matrix<double,6,1>> informationRows; ///< Quality metadata only; no residual evaluation.
};

// Sole owner is the fixed-lag pipeline. Lookup sees only retired geometry.
// 所有权/线程：由固定滞后流水线独占，类内无互斥锁；prepare 的 const 不代表可与 commit 并发。
// ready 除静止时长通过外还要求至少 16 个平面；启动与常规追踪使用不同入图门控。
class LocalMap {
public:
    LocalMap(const LidarParameters&,const ImuParameters&,bool retainDisplayClouds=false);
// 使用当前估计和 IMU 去畸变、传播测量噪声并查询地图；失败返回 nullopt。
// 关联不足仍可返回含 cloud 的 MapUpdate，调用者需检查匹配数和秩，不应将有值等同于跟踪成功。
    std::optional<MapUpdate> prepare(VirtualFrame,const ImuMeasurementDeque&,
        const backend::StateEstimate&,const Calibration* calibration=nullptr,bool captureDebug=false,bool directional=false) const;
    bool hasMappingSupport(const MapUpdate&) const;
    size_t commit(const MapUpdate&,const backend::StateEstimate&,const Calibration* calibration=nullptr);
// 在 accepted 状态复评白化残差及信息矩阵后冻结几何，移动消费 MapUpdate 点容器。
// 最终 commit 应使用退出窗口的冻结状态，避免活动状态的几何提前成为自身约束目标。
    PendingMapCommit pending(MapUpdate&&,const backend::StateEstimate&,const Calibration* calibration=nullptr) const;
    size_t commit(const PendingMapCommit&,const backend::StateEstimate&,const Calibration* calibration=nullptr);
    bool empty() const { return statistics_.nodes==0; }
    bool ready() const { return bootstrapDurationSatisfied_ && statistics_.planes>=16; }
    struct BootstrapStatistics {
        double duration=0;
        size_t frames=0,points=0,resets=0;
        std::string reason="waiting for stationary clouds";
    };
    const BootstrapStatistics& bootstrapStatistics() const {return bootstrapStatistics_;}
    size_t size() const { return statistics_.nodes; }
    const HierarchicalHashMap::Statistics& statistics() const { return statistics_; }
    bool usesCuda() const { return map_.cuda(); }
    std::vector<Eigen::Vector3d> planeCenters() const;
    std::vector<Eigen::Vector3f> voxelCenters(size_t maximumPoints) const;
    std::vector<Eigen::Vector3f> mapPoints(size_t maximumPoints) const;
    std::vector<Eigen::Vector3f> displayScan(MapUpdate&,const ImuMeasurementDeque&,
        const Anchor* optimized,const Calibration* calibration) const;

private:
    LidarParameters parameters_;
    ImuParameters imu_;
    kinematics::Transformation T_BL_;
    const bool retainDisplayClouds_;
    hashvoxel::Options options_;
    HierarchicalHashMap map_;
    HierarchicalHashMap::Statistics statistics_;
    bool bootstrapDurationSatisfied_=false;
    std::optional<backend::StateEstimate> bootstrapReference_;
    Calibration bootstrapCalibration_;
    int64_t bootstrapBeginNs_=0,bootstrapEndNs_=0;
    std::vector<hashvoxel::Sample> bootstrapPoints_;
    std::vector<BootstrapSupport> bootstrapImuMeans_;
    BootstrapStatistics bootstrapStatistics_;
    void resetBootstrap(const std::string&);
};
}
