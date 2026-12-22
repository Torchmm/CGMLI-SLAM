/*
 * 中文阅读导引：
 * 视觉前端对外契约与诊断结构。先初始化相机组并提取，再 addStates 冻结测量，最后关联；关键点与描述子行号在冻结后不能变化。
 * 关联方法由后端单写线程调用；各相机的特征提取可并发，提取器锁由 OrbFrontendFeatures 管理。
 * FrontendAssociationReport::committed 表示批次已接纳，trackingAccepted 表示 coverage 达标；inliers 在当前主路径统计有历史支持的观测数。
 * isInitialized 只描述视觉跟踪状态，不能作为惯性偏置、重力和尺度已联合初始化的证明。
 */
#pragma once
#include <chrono>
#include <atomic>
#include <cstdint>
#include <functional>
#include <utility>
#include <optional>
#include <frontend/OrbFrontendFeatures.hpp>
#include <frontend/FrontendAssociation.hpp>
#include <common/ViFrontendInterface.hpp>
#include <utils/assert_macros.hpp>
namespace cgmli {
/// A verified local-window candidate, not an inserted loop factor. H is conditional
/// fixed-map information in LEFT [rho,theta] coordinates of T_Bold_Bnew.
    struct FrontendLoopCandidate {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
            StateId oldState, currentState;
        kinematics::Transformation T_Bold_Bnew;
        Eigen::Matrix<double, 6, 6> information = Eigen::Matrix<double, 6, 6>::Zero();
    };
    struct FrontendAssociationReport {
        bool committed = false, trackingAccepted = false, metricPose = false;
        double inlierRatio=0, angularRmsFraction=1;
        Eigen::Matrix3d bearingInformation=Eigen::Matrix3d::Zero();
        double translationConfidence(const Eigen::Vector3d& worldAxis) const;
        bool okvisTracking=false;
        size_t localRefinements=0,absoluteAttempts=0,pixelOutliers=0;
        bool predictionRefined=false, largeErrorRecovery=false;
        size_t recoveryStage=0, ransacIterations=0;
        std::optional<kinematics::Transformation> recoveryPose;
        std::string trackingPath="unavailable";
        size_t newTracks = 0, newObservations = 0, initializedTracks = 0, inliers = 0;
        std::string message;
        std::vector<FrontendLoopCandidate> localLoopCandidates;
        std::vector<FeatureMatchDebug> debugMatches;
        frontend_association::KeyframeDecision keyframe;
    };
/**
     * ORB frontend for the managed ViSlamBackend. All association methods run on its
     * single writer thread. Per-camera feature extraction may run concurrently.
     *
     * Contract: initializeRig -> extract all cameras -> addStates(frame,prediction,imu)
     * -> dataAssociationAndInitialization -> supply other factors -> optimize.
     * C版只接纳统一匹配批次；优化、边缘化与发布由后端执行。
     */
/**
     * ORB frontend for the managed ViSlamBackend. All association methods run on its
     * single writer thread. Per-camera feature extraction may run concurrently.
     *
     * Contract: initializeRig -> extract all cameras -> addStates(frame,prediction,imu)
     * -> dataAssociationAndInitialization -> supply other factors -> optimize.
     * A successful association stages measurements; it never solves, marginalizes or
     * publishes a state. Inspect lastAssociationReport() for visual tracking quality.
     */
    class Frontend : public ViFrontendInterface {
    public:
        CGMLI_DEFINE_EXCEPTION(Exception, std::runtime_error)
            EIGEN_MAKE_ALIGNED_OPERATOR_NEW
            explicit Frontend(size_t numCameras, const features::OrbExtractorOptions& options = {});
        ~Frontend() override;
        bool detectAndDescribe(size_t cameraIndex, std::shared_ptr<MultiFrame> frameOut,
            const kinematics::Transformation& T_WC, const std::vector<cv::KeyPoint>* keypoints) override final;
/// Feature indices/descriptors must equal the frozen addStates payload. On any
/// rejected plan the backend and caller associations remain unchanged. Return
/// true means committed ingestion, including bootstrap/low-parallax seed tracks;
/// trackingAccepted is a separate result, never inferred from a match count.
        bool dataAssociationAndInitialization(Estimator& estimator, const ViParameters& params,
            std::shared_ptr<MultiFrame> framesInOut, bool kfPrior, bool* asKeyframe) override final;
        using ImuPropagator = std::function<bool(const ImuMeasurementDeque&, const ImuParameters&,
            kinematics::Transformation&, SpeedAndBias&, const Time&, const Time&,
            Eigen::Matrix<double, 15, 15>*, Eigen::Matrix<double, 15, 15>*)>;
/// Bind the real IMU prediction/preintegration module before starting workers.
/// This legacy interface uses T_WS, whereas backend predictions use T_WB.
/// The built-in IMU implementation is used by default. An override is optional;
/// failure leaves every output unchanged.
        void setImuPropagator(ImuPropagator propagator) { imuPropagator_ = std::move(propagator); }
        bool propagation(const ImuMeasurementDeque&, const ImuParameters&,
            kinematics::Transformation&, SpeedAndBias&, const Time&, const Time&,
            Eigen::Matrix<double, 15, 15>*, Eigen::Matrix<double, 15, 15>*) const override final;
        features::OrbExtractorOptions orbOptions() const { return orbFeatures_.options(); }
        void setOrbOptions(const features::OrbExtractorOptions& options);
/// Prepare calibrated LUTs/static masks before input starts; consumes no frame.
        void prepareOrb(const cameras::NCameraSystem& rig, bool parallel = true);
        int orbMatchingThreshold() const { return orbMatchingThreshold_; }
        void setOrbMatchingThreshold(int threshold);
        void setPoseSolverOptions(const frontend_pose::Options& options);
        void setAssociationOptions(const frontend_association::Options& options);
// 仅在联合接受后、控制线程 join 屏障之后调用，包含视觉失效但惯性接受的历元。
        void observeAcceptedPose(const Time& time,const kinematics::Transformation& pose,
            std::optional<Time> supportedScanEnd=std::nullopt) {
            matchingMotion_.observe(time,pose);
            supportedScanEnd_=supportedScanEnd && *supportedScanEnd==time ? supportedScanEnd : std::nullopt;
        }
        const FrontendAssociationReport& lastAssociationReport() const { return lastReport_; }
/// Metric visual pose tracking has succeeded against finite-range tracks.
/// This is not an IMU bias/gravity/scale initialization certificate.
        bool isInitialized() const { return isInitialized_; }
        /// 当前前端跟踪状态；失败后立即置位，不等到下一次成功提交。
        bool isTrackingLost() const { return trackingLost_.load(); }
        bool loadOrbVocabulary(const std::string& filename, const std::string& expectedProfile, std::string& error);
/// Legacy full-graph import is unavailable in the local window backend.
        bool loadComponent(std::string, const ImuParameters&, const cameras::NCameraSystem&, bool componentFixed = true);
/// Clear together with backend/map when restarting or changing ORB profiles.
        void clear();
/// Drop uncommitted tracking diagnostics after a backend rollback without
/// changing extractors, descriptor profiles or the accepted window's map.
/// Restore the initialization flag saved with that pre-insertion window.
        void resetTrackingState(bool acceptedInitialization=false);
    private:
        struct PoseDecision {
            kinematics::Transformation T_WB;
            size_t inliers = 0;
            double inlierRatio=0, angularRmsFraction=1;
            Eigen::Matrix3d bearingInformation=Eigen::Matrix3d::Zero();
            bool metric = false;
            bool reducedBudget = false;
            bool predictionRefined=false, strongRecovery=false, largeErrorRecovery=false;
            std::set<KeypointIdentifier> rejected;
        };
// This cache lives only for one current frame and is used only to avoid
// repeating an identical relative-pose solve during proposal fallback.
// A hit requires exact equality of correspondence identities, all four
// ray vectors, reference/current frame IDs, initial pose and solver options.
        struct RelativePoseSolveCache {
            EIGEN_MAKE_ALIGNED_OPERATOR_NEW
            bool valid = false;
            uint64_t currentFrameId = 0;
            uint64_t referenceFrameId = 0;
            frontend_pose::RelativeInput input;
            kinematics::Transformation initial;
            pose_solver::PoseSolverOptions options;
            pose_solver::PoseSolverResult result,rotation;
            size_t draws=0,verified=0,guided=0,relativeCalls=0;
            size_t translationDraws=0,sixPointDraws=0;
            double referenceMs=0,rotationMs=0,generalizedMs=0;
            size_t references=0,referenceTimeouts=0;
            bool realtimePolicy = false, translationUncertain = false, attempted = false;
            bool inertialProposals = false, inertialRotation = false;
            std::chrono::steady_clock::time_point deadline{};
            std::set<LandmarkId> triedReliable;
        };
        bool runRansac3d2d(const Estimator&, const frontend_association::Plan&, PoseDecision&,bool forceFullBudget=false,bool trustedPrediction=false) const;
        bool runRansac2d2d(const Estimator&, const frontend_association::Plan&, PoseDecision&,
            RelativePoseSolveCache* relativeCache) const;
        class DBoW;
        std::unique_ptr<DBoW> dBow_;
        int getFilteredDBoWResult(const std::unique_ptr<DBoW>&, const std::vector<cv::Mat>&,
            std::vector<std::pair<StateId, double>>&) const;
        bool verifyRecognisedPlace(const Estimator&, const ViParameters&,
            std::shared_ptr<const MultiFrame>, std::shared_ptr<const MultiFrame>,
            kinematics::Transformation&, Eigen::Matrix<double, 6, 6>&, int minInliers = 10);
        void queryLocalPlaces(const Estimator&, const ViParameters&);
        features::OrbFrontendFeatures orbFeatures_;
        bool isInitialized_ = false;
        const size_t numCameras_;
        int orbMatchingThreshold_ = 64;
        frontend_pose::Options poseOptions_;
        frontend_association::Options associationOptions_;
        frontend_pose::ConstantVelocityHistory matchingMotion_;
        std::atomic_bool trackingLost_{ false };
        StateId lastAssociatedState_;
        FrontendAssociationReport lastReport_;
        std::optional<Time> supportedScanEnd_;
        std::size_t absoluteBudgetEpochs_=0;
        static constexpr unsigned kStableStartupMetricFrames = 12;
        unsigned startupMetricStreak_ = 0;
        ImuPropagator imuPropagator_;
    };
}
