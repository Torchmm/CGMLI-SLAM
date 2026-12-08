#pragma once

#include "LidarFrontend.hpp"
#include "HierarchicalHashMap.hpp"
#include <backend/BackendTypes.hpp>
#include <array>

namespace cgmli::lidar {

struct Calibration {
    kinematics::Transformation T_BL;
    double offsetSeconds=0;
};

struct PlaneMatch {
    Point raw;
    Eigen::Vector3d pointInBody, normal, center;
    PointBiasJacobian biasJacobian=PointBiasJacobian::Zero();
    Eigen::Matrix<double,6,1> referenceBias=Eigen::Matrix<double,6,1>::Zero();
    double dt=0, invSigma=0, gravity=0;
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

struct MapUpdate {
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
    std::optional<ScanDebug> debug;
};

// No factors, IMU samples, raw scan, or rematching capability. This bounded value
// waits for retirement; only the frozen outgoing state may place its geometry.
struct PendingMapCommit {
    std::vector<Point> cloud;
    std::vector<Eigen::Matrix3f> covariance;
    std::vector<MapUpdate::PointCalibrationMotion> cloudMotion;
    Calibration calibration;
    backend::StateEstimate seed;
    size_t rank=0,admitted=0,survivors=0;
    bool bootstrap=false,qualityPassed=false;
    BootstrapSupport bootstrapSupport;
    double maximumRange=0,maximumDt=0;
    std::vector<backend::FactorId> factorIds;
    std::vector<Eigen::Matrix<double,6,1>> informationRows; ///< Quality metadata only; no residual evaluation.
};

// Sole owner is the fixed-lag pipeline. Lookup sees only retired geometry.
class LocalMap {
public:
    LocalMap(const LidarParameters&,const ImuParameters&,bool retainDisplayClouds=false);
    std::optional<MapUpdate> prepare(VirtualFrame,const ImuMeasurementDeque&,
        const backend::StateEstimate&,const Calibration* calibration=nullptr,bool captureDebug=false) const;
    bool hasMappingSupport(const MapUpdate&) const;
    size_t commit(const MapUpdate&,const backend::StateEstimate&,const Calibration* calibration=nullptr);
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
