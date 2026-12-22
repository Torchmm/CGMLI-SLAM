/*
 * 中文阅读导引：
 * 前端到全球面 PoseLib 包装层的适配契约。data 与 observations 等长且严格同序，返回的 inlier 下标必须沿此映射解释。
 * GeneralizedRay 在机体参考系中具有相机中心和单位方向，因此同相机与跨相机输入可进入同一个非中心求解。
 * Options 包含通用验收和预算参数；当前 Frontend::runRansac3d2d 另行固定 10 内点、严格大于 0.7 比例以及 50 次采样预算，应结合调用点阅读。
 */
#pragma once
#include <cstdint>
#include <utils/Time.h>
#include <optional>
#include <common/FrameTypedefs.hpp>
#include <visual/pose_solver/PoseSolverTypes.hpp>
#include <string>
#include <map>
namespace cgmli {
class MultiFrame;
struct EstimatorParameters;
namespace frontend_pose {
using Extrinsics=std::vector<kinematics::Transformation>;
struct Observation {
    KeypointIdentifier key;
    LandmarkId landmark;
};
struct AbsoluteInput {
    pose_solver::AbsolutePoseCorrespondences data;
    std::vector<Observation> observations;
};
struct RelativeObservation {
    KeypointIdentifier first,second;
    LandmarkId landmark;
};
struct RelativeInput {
    pose_solver::RelativePoseCorrespondences data;
    std::vector<RelativeObservation> observations;
};
struct Options {
    pose_solver::PoseSolverOptions solver;
    std::size_t minimumAbsoluteInliers=10,minimumRelativeInliers=11,minimumLoopLandmarks=8;
    double absoluteInlierRatio=0.7,relativeInlierRatio=0.8,rotationDominanceRatio=0.8;
    double loopPixelSigma=1.0;
// Only the minimum sampling floor changes. PoseLib confidence stopping, the
// full maximum budget and all frontend acceptance gates remain in force.
    bool adaptiveAbsoluteBudget=true;
    std::size_t trackingMinIterations=20,fullRansacPeriod=30,minimumBudgetCorrespondences=60;
    double budgetPredictionInlierRatio=0.9,budgetPredictionRmsFraction=0.5;
    bool valid() const;
};
// 用已接受 Body 位姿外推世界平移/角速度；时间单位秒，失败不修改 output。
// 调用者负责只选接受历史，不能把当前待验收帧纳入 previous/latest。
bool constantVelocityPrediction(const kinematics::Transformation& previous,
    const kinematics::Transformation& latest,double historySeconds,double predictionSeconds,
    kinematics::Transformation& output);
// 保存相邻两次接受结果，独立于边缘化后的存活窗口；observe 只能接收成功快照。
class ConstantVelocityHistory {
public:
    void observe(const Time& time,const kinematics::Transformation& pose) {
        if(latest_ && time<latest_->time) {clear();return;}
        if(!latest_ || time>latest_->time) {previous_=latest_;latest_=Sample{time,pose};}
        else latest_->pose=pose;
    }
    bool predict(const Time& time,kinematics::Transformation& output) const {
        return previous_ && latest_ && time>latest_->time
            && constantVelocityPrediction(previous_->pose,latest_->pose,(latest_->time-previous_->time).toSec(),
                (time-latest_->time).toSec(),output);
    }
    void clear() {previous_.reset();latest_.reset();}
private:
    struct Sample {Time time;kinematics::Transformation pose;};
    std::optional<Sample> previous_,latest_;
};
/// Exact half-ray/angular checks, independent of a solver result. Used only to
/// choose a sampling budget, never as a visual acceptance certificate.
bool absolutePredictionHealthy(const pose_solver::AbsolutePoseCorrespondences&,
    const kinematics::Transformation& T_WB,const Options&);
/// Extrinsics map each camera into the solver reference B. The solver's S labels
/// are generic reference-frame labels: feeding T_BC makes its outputs T_WB/T_B1B2.
bool makeRay(const MultiFrame& frame,const KeypointIdentifier& key,const Extrinsics& extrinsics,
    pose_solver::GeneralizedRay& ray);
AbsoluteInput absoluteInput(const MultiFrame& frame,const MapPoints& landmarks,const Extrinsics& extrinsics);
/// Initialized finite points already evaluated by this proposal; preserve observation order.
AbsoluteInput absoluteInput(const MultiFrame& frame,const std::map<LandmarkId,Eigen::Vector3d>& points,const Extrinsics& extrinsics);
RelativeInput relativeInput(const MultiFrame& first,const MultiFrame& second,
    const Extrinsics& firstExtrinsics,const Extrinsics& secondExtrinsics);
RelativeInput relativeInput(const MultiFrame& first,const MultiFrame& second,
    const Extrinsics& firstExtrinsics,const Extrinsics& secondExtrinsics,bool rankDescriptors);
// Proposal-local index. The current frame and extrinsics must stay
// unchanged while comparing historical candidates.
class RelativeRayIndex {
public:
    RelativeRayIndex(const MultiFrame&,const Extrinsics&);
    RelativeInput match(const MultiFrame& reference,const Extrinsics&,bool rankDescriptors) const;
private:
    using Ray=std::pair<KeypointIdentifier,pose_solver::GeneralizedRay>;
    using Groups=std::map<LandmarkId,std::vector<Ray>>;
    const MultiFrame& current_;
    Groups rays_;
};
int relativeDescriptorDistance(const MultiFrame& first,const MultiFrame& second,const RelativeObservation&);
/// Compose T_WB2 = T_WB1*T_B1B2 only for a metric full-pose result. Otherwise keep
/// the predicted world position and use the estimated rotation; unit central-camera
/// baseline never becomes a fabricated one-metre body displacement.
bool relativeWorldSeed(const kinematics::Transformation& firstPose,
    const kinematics::Transformation& predicted,const pose_solver::PoseSolverResult& result,
    bool rotationOnly,kinematics::Transformation& seed);
/// Compare sensor-origin poses against an actual IMU prediction. Bounds have
/// physical units and grow with elapsed time; they do not claim a covariance test.
bool inertialPoseConsistent(const kinematics::Transformation& prediction,
    const kinematics::Transformation& candidate,double elapsedSeconds,
    const EstimatorParameters&,std::string* reason=nullptr);
/// Conditional fixed-landmark information in LEFT [rho,theta] tangent of T_reference_body.
/// Pixel covariance is propagated through each camera's back-projection Jacobian.
/// Failure does not overwrite information; no damping is fabricated to fill null space.
bool absoluteInformation(const MultiFrame& frame,const Extrinsics& extrinsics,const AbsoluteInput& input,
    const pose_solver::PoseSolverResult& result,double pixelSigma,double pyramidScale,
    Eigen::Matrix<double,6,6>& information);
} }
