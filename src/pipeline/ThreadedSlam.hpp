/**
 * 【中文阅读导航】
 * 流水线所有者与跨线程状态清单。
 * preparedFrame_ 是已提取但未插入的当前输入；pendingFrame_ 是待验收事务；latestLocal_ 是接受缓存。
 * 估计图由控制线程和单个优化工作线程按阶段交接写权限，不允许同时关联和求解。
 * Publication 与可视化副本经各自队列转移，消费者不应修改后端内部存储。
 */
#pragma once
#include <pipeline/RuntimeStationarity.hpp>
#include <common/TaskPool.hpp>

#include <atomic>
#include <chrono>
#include <exception>
#include <future>
#include <mutex>
#include <optional>
#include <thread>
#include <pipeline/StateOutput.hpp>
#include <backend/GlobalSlamGraph.hpp>
#include <frontend/Frontend.hpp>
#include <visualization/ViVisualizer.hpp>
#include <lidar/LidarFrontend.hpp>
#include <lidar/LocalMap.hpp>
#include <utils/ThreadsafeQueue.hpp>
#include <utils/Timer.hpp>

namespace cgmli {
/**
 * Native visual/inertial SLAM pipeline. One estimator writer stages real inputs,
 * solves/marginalizes atomically, then publishes an immutable successful result.
 * Historical loop closure/BA owns a separate graph and never overwrites the local
 * marginal prior. Configure output callbacks before the first processFrame().
 * Current-image extraction overlaps the preceding backend transaction using a
 * coherent accepted-state cache. Association/insertion waits for that writer.
 * processFrame, stopThreading and exports run on the same control thread.
 */
class ThreadedSlam : public ViInterface {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    CGMLI_DEFINE_EXCEPTION(Exception,std::runtime_error)
    ThreadedSlam(ViParameters&,std::string vocabularyPath,
        std::shared_ptr<ViVisualizer::Output> visualizationOutput={});
    ~ThreadedSlam() override;
    bool addImages(const Time&,const std::map<size_t,cv::Mat>&,
        const std::map<size_t,cv::Mat>& depthImages={}) override final;
    /// Synchronous approximation at referenceTime; preserve per-camera source
    /// timestamps for diagnostics and bearing compensation. The fixed image_delay is added once.
    bool addImagesWithTimestamps(const Time& referenceTime,const std::map<size_t,cv::Mat>&,
        const std::map<size_t,Time>& originalTimes,const std::map<size_t,cv::Mat>& depthImages={});
    bool addImuMeasurement(const Time&,const Eigen::Vector3d&,const Eigen::Vector3d&) override final;
    bool addLidarMeasurement(const Time&,const Eigen::Vector3d&) override final;
    bool addLidarScan(int64_t scanEndNs,std::vector<lidar::Point> points);
    bool addDepthMeasurement(const Time&,const cv::Mat&,const std::optional<cv::Mat>& = std::nullopt) override final;
    void setBlocking(bool value) override final { blocking_=value; }
    bool processFrame();
    /// Control-thread diagnostic for replay/drain loops; waiting for IMU still
    /// counts as pending input. A terminal fault quarantines that input while
    /// any previously launched worker still counts. Do not poll from an output worker.
    bool hasPendingWork() const { return optimizationTask_.valid() || (!faulted_ && (staged_ || preparedFrame_ || !epochQueue_.Empty())); }
    /// Input-consumption diagnostic for a single-thread replay producer. A frame
    /// already handed to the backend does not prevent feeding the next image/IMU.
    bool hasPendingImages() const { return !faulted_ && (preparedFrame_ || !epochQueue_.Empty()); }
    /// A broken physical IMU interval cannot be repaired by retrying an optimizer.
    /// Stop this instance and explicitly initialize a new estimation segment.
    bool hasFatalError() const { return faulted_; }
    /// Control thread only. Includes the new segment until geometry confirms tracking.
    bool awaitingReinitialization() const { return recoveryStarted_.has_value(); }
    void stopThreading();
    void setFinalTrajectoryCsvFile(const std::string& path,bool rpg=false) { trajectoryFile_=path; rpg_=rpg; }
    void setMapCsvFile(const std::string& path) { mapFile_=path; }
    void writeFinalTrajectoryCsv();
    void doFinalBa();
    bool saveMap();
    bool saveLidarMap(const std::string& path);
    // LiDAR/depth submapping remains deferred and reports unavailable.
    bool exportSe2Map() { return false; }
    bool createFinalSe2Map() { return false; }
    bool needsNewLidarKeyframe() { return false; }
    void writeDebugStatisticsCsv(const std::string&);
    using AlignmentPublishCallback=std::function<void(const Time&,const kinematics::Transformation&,
        const std::vector<Eigen::Vector3f,Eigen::aligned_allocator<Eigen::Vector3f>>&,bool)>;
    void setAlignmentPublishCallback(const AlignmentPublishCallback& callback) { alignmentCallback_=callback; }
    std::string lastError() const;
private:
    // Standalone regression access permits deterministic failed-solve injection
    // without exposing a production callback that could mutate a running writer.
    friend struct ThreadedSlamRegressionAccess;
    // 输入 epoch 只含同步参考时刻及配置顺序下的相机测量；LIO epoch 可以没有真实图像。
    struct EpochInput {
        Time timestamp;
        std::vector<CameraMeasurement> cameras;
    };
    // 完整接受结果的输出所有权单元；states/points 用共享副本承载，不暴露求解参数地址。
    struct Publication {
        State state{};
        TrackingState tracking{};
        std::shared_ptr<pipeline::StateHistory> states;
        std::shared_ptr<MapPointVector> points;
    };
    void initialize();
    void configureRig();
    bool recoveryEvidence(const MultiFramePtr&);
    void resetSegment();
    bool collectImu(const Time&);
    bool predict(const MultiFrame&,State&);
    void extract(const MultiFramePtr&,const State&);
    void cacheFeatureDebug(const MultiFramePtr&);
    void prepareFeatureDebug(const MultiFramePtr&,const FrontendAssociationReport&);
    bool stage(const MultiFramePtr&,const State&);
    bool prepareLidar(const std::optional<backend::StateEstimate>&,const State&);
    bool stageLidar(ViSlamBackend&);
    bool prepareVisualRetry(bool preflight);
    void commitLidar(const backend::StepReport&);
    void refreshLidarMapView(const Time& stamp,bool points);
    void insertLidar(const lidar::PendingMapCommit&,const backend::StateEstimate&,const lidar::Calibration*);
    bool finishLidarCommit();
    void launchOptimization();
    bool waitForOptimization();
    bool finishOptimization();
    void optimizeAndPublish();
    // 单次事务的相机标定变量权限及诊断。门控决策先于求解，失败重试可能冻结被拒参数。
    struct CameraCalibrationDecision {
        bool rotation=false, timeOffset=false, translation=false;
        double angularVariation=0, angularSecondAxis=0, accelerationVariation=0;
        double velocityVariation=0, translationSpan=0, speed=0, gateMs=0;
        size_t temporalTracks=0, timedTracks=0;
        const char* phase="CALIB_FIXED";
        const char* reason="disabled";
    };
    CameraCalibrationDecision cameraCalibrationDecision();
    struct CalibrationMotion {
        double angularVariation=0, angularSecondAxis=0, accelerationVariation=0;
        double velocityVariation=0, translationSpan=0, speed=0;
        double attitudeSpan=0,leverArmExcitation=0;
        bool ready=false, rotation=false, timeOffset=false, translation=false;
    };
    CalibrationMotion calibrationMotion(bool checkLeverArm=false) const;
    struct LidarCalibrationDecision {
        bool rotation=false,timeOffset=false,translation=false;
        size_t matches=0,timedMatches=0;
        double attitudeSpan=0,leverArmExcitation=0;
        const char* reason="disabled";
    };
    LidarCalibrationDecision lidarCalibrationDecision() const;
    lidar::Calibration lidarCalibration() const;
    void recordLidarCalibration(const LidarCalibrationDecision&,const backend::StepReport&);
    static CameraCalibrationDecision calibrationRetryDecision(CameraCalibrationDecision,
        const std::vector<backend::BlockKey>& rejected);
    void recordCameraCalibration(const CameraCalibrationDecision&, const backend::StepReport&);
    std::string cameraCalibrationViolation(const backend::ParameterBlock&) const;
    bool validateSolution(const backend::BackendGraph&,std::string&,bool& lostVisualSupport) const;
    void rollbackPendingFrame();
    void publishStep(const backend::StepReport&);
    struct VisualizationJob {
        std::shared_ptr<ViVisualizer::VisualizationData> data;
        std::shared_ptr<const MultiFrame> frame;
        std::shared_ptr<const backend::BackendSnapshot> snapshot;
    };
    void prepareVisualization(const Publication&,const backend::StepReport&);
    static void finishVisualization(const VisualizationJob&);
    void publishingLoop();
    void visualizationLoop();
    void setError(std::string);
    void setFatalError(std::string);
    void updateGlobalHistory();
    void queuePublication(Publication);
    // 配置在实例内保存；后端选项由 initialize 转换，运行中不随外部配置对象任意变化。
    ViParameters parameters_;
    backend::BackendOptions options_;
    ViSlamBackend estimator_;
    std::optional<Frontend> frontend_;
    std::shared_ptr<ViVisualizer::Output> visualizationOutput_;
    std::unique_ptr<lidar::Frontend> lidarFrontend_;
    std::unique_ptr<lidar::LocalMap> lidarMap_;
    uint64_t startupImuAttempts_=0;
    bool captureLidarDebug_=false;
    std::shared_ptr<ViVisualizer::LidarDebugData> lidarViewThisStep_;
    std::shared_ptr<const std::vector<Eigen::Vector3f>> lidarMapView_;
    std::optional<Time> lidarMapViewTime_;
    bool lidarMapViewDirty_=false;
    // Read by the control thread only after joining the previous solve.
    std::optional<Time> lastMotionSupport_;
    std::optional<Time> recoveryStarted_;
    MultiFramePtr recoveryReference_;
    std::optional<Time> recoveryScanTime_,lastLidarSupport_;
    std::vector<lidar::Point> recoveryScan_;
    bool recoveryBootstrap_=false;
    uint64_t segment_=0;
    std::vector<pipeline::StateHistory> completedSegments_;
    // 每个锚状态负责的 LiDAR 时间区间，保存原始 IMU、待提交地图更新与对应因子身份。
    struct LidarInterval {
        StateId id;
        Time begin,end;
        ImuMeasurementDeque imu;
        std::optional<lidar::MapUpdate> prepared;
        std::vector<backend::FactorId> factorIds;
        lidar::PendingMapCommit::Wall wall;
    };
    bool lidarSupportedThisStep_=false;
    std::deque<LidarInterval> lidarIntervals_;
    std::map<StateId,lidar::PendingMapCommit> pendingLidarMap_;
    std::vector<StateId> stagedLidar_;
    StateId scheduledLidarAnchor_;
    size_t lidarMatchesThisStep_=0,lidarRankThisStep_=0,lidarFactorUpdates_=0,lidarMapCommits_=0,lidarExpired_=0;
    std::mutex lidarInputMutex_; // Serializes scan ordering with LIO epoch enqueue.
    // 独立全局图用于输出校正/回环；局部窗口的边缘化先验不是此对象的持久化副本。
    std::unique_ptr<backend::GlobalSlamGraph> global_;
    std::atomic_bool blocking_{false},shutdown_{false},stopping_{false},faulted_{false};
    // Input callbacks may have independent producers. Keep diagnostic counters
    // per instance rather than using old glog macros with shared static counters.
    std::atomic<uint64_t> droppedCameraPackets_{0},droppedImuSamples_{0};
    uint64_t startupImageDrops_=0,imuCoverageWaits_=0; // Control-thread diagnostics only.
    // 三个工作角色分离：优化独占图写权限，发布执行接受结果回调，可视化只消费绘图副本。
    // One estimator owner, one feature lane (secondary camera then
    // association), and two bounded slots for map writes and staging.
    TaskPool writer_{1},features_{1},background_{2};
    JoinedTask<void> optimizationTask_;
    std::thread publishingThread_,visualizationThread_;
    threadsafe::Queue<EpochInput> epochQueue_;
    threadsafe::Queue<ImuMeasurement,Eigen::aligned_allocator<ImuMeasurement>> imuQueue_;
    threadsafe::Queue<Publication> publicationQueue_;
    threadsafe::Queue<VisualizationJob> visualizationQueue_;
    // 控制线程消费输入后保留的积分缓冲，需要同时覆盖当前积分和运行期静止检测窗口。
    ImuMeasurementDeque imuBuffer_;
    std::deque<pipeline::RuntimeVisualFrame> stationaryVisualHistory_;
    AlignedMap<StateId,ImuMeasurementDeque> imuByFrame_;
    AlignedMap<StateId,Eigen::Vector3d> gyroByFrame_;
    // localHistory 保存局部接受状态；outputHistory 可含独立全局图校正，用于最终输出。
    pipeline::StateHistory localHistory_,outputHistory_;
    std::map<uint64_t,MapPoint> pointHistory_;
    State latestLocal_{},previousLocal_{};
    // Control-thread cache: refresh pose and calibration together only after join.
    // Reading the live snapshot during extraction could mix two accepted revisions.
    std::shared_ptr<const backend::BackendSnapshot> extractionSnapshot_;
    // Control-thread thumbnail cache follows accepted window membership, plus the
    // pending/prepared images. Immutable snapshots remain alive for the visualizer.
    std::map<uint64_t,std::shared_ptr<const ViVisualizer::FeatureFrame>> featureDebugFrames_;
    std::shared_ptr<const ViVisualizer::FeatureDebugData> pendingFeatureDebug_;
    // One extracted next frame may wait here while the previous staged insertion
    // is retried. It is not yet visible to the estimator or the backend worker.
    // 预提取的下一帧尚未插入图；等待前一帧重试时可以保留它，不必重复提取。
    MultiFramePtr preparedFrame_;
    State preparedPrediction_{};
    StateId preparedFromState_;
    // Worker input remains unchanged from launch until the corresponding join.
    // 优化工作线程本轮输入，从 launch 到 join 保持稳定，不能在控制线程覆盖。
    MultiFramePtr pendingFrame_;
    std::optional<std::chrono::steady_clock::time_point> lastWindowTime_;
    ImuMeasurementDeque pendingImu_;
    FrontendAssociationReport pendingAssociation_;
    backend::SolveBudget pendingBudget_;
    // Exact pre-insertion checkpoint: includes numeric blocks, frozen prior and
    // managed observations. Rollback never tries to subtract a committed Schur prior.
    // 回滚点包含数值和拓扑及先验；不能通过“逆向减去”已经形成的 Schur 信息来恢复。
    std::optional<ViSlamBackend> stagedCheckpoint_;
    // One private staging copy from the accepted revision. Declared after
    // estimator_ so the async reader is always joined before its source dies.
    JoinedTask<ViSlamBackend> nextCandidate_;
    JoinedTask<void> stagingRetirement_;
    std::chrono::steady_clock::time_point preparedStarted_,pendingStarted_;
    double pendingStageMs_=0,pendingWaitMs_=0,pendingCandidateMs_=0;
    bool pendingPrefetched_=false;
    backend::StateEstimate pendingPrediction_;
    double pendingPredictionSeconds_=0;
    size_t pendingVisualLandmarks_=0;
    int optimizationAttempts_=0;
    int consecutiveLightweightFrames_=0;
    // Worker-owned stage progress. A failed solve cannot advance either stage.
    unsigned rotationCalibrationUpdates_=0, timeCalibrationUpdates_=0, trackingCalibrationUpdates_=0;
    size_t lidarRotationUpdates_=0,lidarTranslationUpdates_=0,lidarTimeUpdates_=0;
    std::string lidarCalibrationPhase_;
    std::optional<CameraCalibrationDecision> pendingCalibrationRetry_;
    std::string cameraCalibrationPhase_;
    bool frontendWasInitialized_=false;
    bool accepted_=false,staged_=false,vocabularyLoaded_=false;
    bool optimizationRetryable_=true; // Worker writes; control thread reads only after join.
    std::exception_ptr optimizationError_;
    uint64_t nextId_=1;
    std::string vocabularyPath_,trajectoryFile_,mapFile_;
    bool rpg_=false;
    TrackingState latestTracking_{};
    mutable std::mutex errorMutex_;
    std::string error_;
    AlignmentPublishCallback alignmentCallback_;
    // Single writer, drained before the next map read, reset or export.
    JoinedTask<void> lidarCommit_;
};
}
