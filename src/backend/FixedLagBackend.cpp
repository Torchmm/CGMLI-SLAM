/*
 * 中文阅读导引：FixedLagBackend.cpp
 * 固定滞后后端的事务协调层：接收前端帧与观测，调度优化、健康/标定决策、窗口裁剪，最后发布一致快照。
 * 修改先发生在候选窗口；失败时保留上一接受版本，成功后才更新窗口与可供读线程使用的不可变快照。
 * 前端 refine 仅放开最新且尚未发布状态的 pose 与 speedBias，历史位姿、深度、标定和重力均冻结；
 * 它使用独立 DenseQR 局部求解和显式像素外点处理，不等同于后端窗口优化或两帧轻量求解。
 */
#include "FixedLagBackend.hpp"
#include "WindowJournal.hpp"
#include "GravityDirection.hpp"
#include "BackendFactors.hpp"
#include "WindowVisualFactor.hpp"
#include <factor/BodyImuFactor.hpp>
#include <Eigen/Cholesky>
#include <cmath>
#include <exception>
#include <future>
#include <common/TaskPool.hpp>
#include <functional>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <set>
#include <glog/logging.h>
#include <visual/MultiFrame.hpp>

namespace cgmli { namespace backend {
namespace {
// Solve can change only these fields before structural edits are journaled.
struct FactorUndo {
    FactorLifecycle lifecycle;
    std::shared_ptr<::ceres::CostFunction> cost;
    std::string reason;
};
// A short IMU edge can join two otherwise floating poses after a stored gap.
// Follow only pose-to-pose dependencies. Shared calibration, gravity and a
// velocity-only prior cannot attach an inertial segment to a world position.
bool hasPoseAnchor(const BackendGraph& graph,BlockKey oldest,BlockKey newest) {
    std::set<BlockKey> anchored{oldest};
    if(graph.prior) for(auto key:graph.prior->keys())
        if(key.kind==BlockKind::Pose) anchored.insert(key);
    std::map<BlockKey,std::set<BlockKey>> links;
    for(const auto& item:graph.factors) {
        const auto& factor=item.second;
        if(!factor.participates()) continue;
        std::optional<BlockKey> first;
        bool multiple=false;
        for(auto key:factor.keys) if(key.kind==BlockKind::Pose) {
            if(!first) { first=key; continue; }
            multiple=true;
            links[*first].insert(key);
            links[key].insert(*first);
        }
        if(first && !multiple && factor.kind!=FactorKind::Visual && factor.kind!=FactorKind::Imu)
            anchored.insert(*first);
    }
    std::vector<BlockKey> queue(anchored.begin(),anchored.end());
    for(size_t i=0;i<queue.size();++i) {
        const auto key=queue[i];
        if(key==newest) return true;
        const auto it=links.find(key);
        if(it!=links.end()) for(auto neighbor:it->second)
            if(anchored.insert(neighbor).second) queue.push_back(neighbor);
    }
    return false;
}
}
FixedLagBackend::FixedLagBackend(const BackendOptions& o) : options_(o),window_(o),optimizer_(o) { options_.validate(); }
SolveReport FixedLagBackend::refineFrontendState(StateId id,int iterations,int threads,bool initialized) {
    SolveReport report;
    if(window_.order_.empty() || window_.order_.back()!=id || iterations<1 || threads<1) {
        report.message="frontend refinement requires the newest unpublished state and a valid budget";return report;
    }
    if(const auto published=snapshot()) for(const auto& state:published->states) if(state.id==id) {
        report.message="frontend refinement cannot change published state";return report;
    }
    // 局部 refine 在图副本上运行，只将最新 pose/speedBias 的被接受数值写回；
    // 历史状态已发布时拒绝进入，避免前端覆盖读者已见到的估计。
    auto graph=window_.graph_;
    for(auto& item:graph.blocks) item.second.constant=
        item.first!=BlockKey::pose(id) && item.first!=BlockKey::speedBias(id);
    // Do not discard visual measurements at an inaccurate prediction. The
    // frontend explicitly removes four-pixel outliers after this local solve.
    for(auto& item:graph.factors) item.second.nisThreshold=std::numeric_limits<double>::infinity();
    if(!initialized) {
        auto reference=graph.blocks.at(BlockKey::pose(id));
        auto pose=blockPose(reference);pose.set(window_.estimate(window_.order_.front())->T_WB.r(),pose.q());
        reference.value=ParameterBlock::pose(reference.key,pose,id).value;
        Eigen::Matrix<double,3,6> S=Eigen::Matrix<double,3,6>::Zero();S.leftCols<3>().setIdentity();S*=1e4;
        auto prior=makeParameterPrior(reference,S);prior.lifecycle=FactorLifecycle::Active;
        prior.id=window_.nextFactorId_;graph.factors.emplace(prior.id,std::move(prior));
    }
    // 此处是前端独立预算：关闭 NIS pre-gate/refit，固定 Host + DenseQR，
    // 时间设为极大值；常见的后端 40 ms 选项不构成本次局部优化的墙钟上限。
    auto options=options_;options.maxIterations=iterations;options.maxOutlierRefits=0;
    options.preferLandmarkSchur=false;options.visualBatchMode=VisualBatchMode::Host;
    options.linearSolver=BackendLinearSolver::DenseQr;
    BackendOptimizer local(options);SolveBudget budget;
    budget.maxIterations=iterations;budget.minIterations=0;budget.numThreads=threads;
    budget.timeSeconds=std::numeric_limits<double>::max();budget.skipPreNis=true;budget.allowOnlineSchur=false;
    report=local.optimize(graph,{},budget);
    if(report.accepted) for(const auto key:{BlockKey::pose(id),BlockKey::speedBias(id)})
        window_.graph_.blocks.at(key).value=graph.blocks.at(key).value;
    return report;
}
bool FixedLagBackend::append(const StateEstimate& prediction,const MultiFrame& frame,
    const ImuMeasurementDeque& imu,std::string& error) {
    return mutableWindow().appendMeasurements(prediction,frame,&imu,error);
}
bool FixedLagBackend::initializeCalibration(const std::vector<ParameterBlock>& blocks, std::string& error) {
    if (window_.size()) { error="calibration must be initialized before any FusionEpoch"; return false; }
    auto candidate=window_;
    // Validate the whole calibration insertion on a copy; a later invalid block must
    // not leave only half of the camera/LiDAR calibration installed.
    for (auto block:blocks) {
        if (!block.key.isCalibration()) { error="initialization accepts calibration blocks only"; return false; }
        block.constant=true;
        if (!candidate.addParameter(std::move(block),error)) return false;
    }
    window_=std::move(candidate); return true;
}
bool FixedLagBackend::initializeGravityDirection(const Eigen::Vector3d& direction,double sigmaRad,std::string& error) {
    if(window_.size() || !validGravityDirection(direction) || !std::isfinite(sigmaRad) || sigmaRad<=0) {
        error="invalid or late gravity-direction initialization";return false;
    }
    auto candidate=window_;
    if(!candidate.addParameter(ParameterBlock::gravityDirection(direction),error)) return false;
    FactorRecord prior;prior.kind=FactorKind::Other;prior.keys={BlockKey::gravityDirection()};
    prior.cost=std::make_shared<GravityDirectionPrior>(direction,sigmaRad);
    const auto added=candidate.addFactor(std::move(prior));
    if(!added.accepted()) {error=added.message;return false;}
    if(!candidate.valid(error)) return false;
    window_=std::move(candidate);return true;
}
bool FixedLagBackend::applyFrontendUpdate(StateId id,const std::optional<kinematics::Transformation>& T_WB,
    const std::vector<KeypointIdentifier>& rejected,std::string& error) {
    checkedBefore_=0;
    if(window_.order_.empty() || window_.order_.back()!=id) {
        error="frontend consensus may only update the newest active epoch"; return false;
    }
    if(T_WB) {
        const auto published=snapshot();
        if(published) for(const auto& state:published->states) if(state.id==id) {
            error="frontend reseeding cannot overwrite an already published pose"; return false;
        }
        if(!ParameterBlock::pose(BlockKey::pose(id),*T_WB,id).valid(&error)) return false;
    }
    // With no topology changes, the checked pose is the only write.
    // Validate the window before it and retain the existing block's storage.
    if(rejected.empty()) {
        if(!window_.valid(error)) return false;
        if(T_WB) window_.graph_.blocks.at(BlockKey::pose(id)).value=ParameterBlock::pose(BlockKey::pose(id),*T_WB,id).value;
        return true;
    }
    auto staged=window_;
    for(const auto& key:rejected) {
        const auto observation=staged.landmarks_.find(key);
        if(key.frameId!=id.value() || !observation || observation->use==ObservationUse::Absorbed) {
            error="frontend cannot reject missing, historical or other-epoch evidence"; return false;
        }
        if(!staged.removeObservationImpl(key,error)) return false;
    }
    if(T_WB) staged.graph_.blocks.at(BlockKey::pose(id)).value=ParameterBlock::pose(BlockKey::pose(id),*T_WB,id).value;
    if(!staged.valid(error)) return false;
    window_=std::move(staged); return true;
}
bool FixedLagBackend::applyFrontendBatch(StateId id,const VisualUpdateBatch& batch,
    const std::optional<kinematics::Transformation>& T_WB,SensorHealth visual,bool keyframe,std::string& error) {
    return applyFrontendBatchImpl(id,batch,T_WB,visual,keyframe,error,false);
}
bool FixedLagBackend::applyFrontendBatchImpl(StateId id,const VisualUpdateBatch& batch,
    const std::optional<kinematics::Transformation>& T_WB,SensorHealth visual,bool keyframe,std::string& error,bool disposable) {
    checkedBefore_=0;
    if(window_.order_.empty() || window_.order_.back()!=id) {
        error="frontend batch requires the newest active epoch"; return false;
    }
    const auto published=snapshot();
    if(published) for(const auto& state:published->states) if(state.id==id) {
        error="frontend batch must precede publication of its epoch"; return false;
    }
    if(!batch.removedObservations.empty()) {
        error="frontend association cannot rewrite historical evidence"; return false;
    }
    // Only tentative, unused seeds may be reclaimed by admission control. They
    // have no rho, live residual or absorbed information; mature points still
    // require the explicit backend Schur-retirement API.
    for(auto seed:batch.retiredLandmarks) {
        const auto point=window_.landmarks().find(seed);
        if(!point || point->initialized || window_.graph().blocks.count({BlockKind::Landmark,seed.value()})) {
            error="frontend can retire only uninitialized seeds"; return false;
        }
        for(const auto& key:window_.landmarks().ofLandmark(seed)) {
            const auto observation=window_.landmarks().find(key);
            if(key.frameId==id.value() || !observation || observation->use!=ObservationUse::TrackingOnly
                || observation->factorId || window_.landmarks().consumed(key)) {
                error="frontend seed retirement would discard active/absorbed evidence"; return false;
            }
        }
    }
    for(const auto& observation:batch.observations) if(observation.key.frameId!=id.value()) {
        error="frontend extra observations must belong to the current epoch"; return false;
    }
    // A malformed depth initialization must not affect an unrelated track. Each
    // promoted seed must already have, or receive in this batch, a current view.
    std::set<LandmarkId> currentViews;
    for(const auto& observation:batch.observations) currentViews.insert(observation.landmark);
    for(const auto& key:window_.landmarks().inFrame(id)) currentViews.insert(window_.landmarks().find(key)->landmark);
    for(const auto& initialization:batch.initializations) {
        const bool current=currentViews.count(initialization.id)!=0;
        if(!current) { error="frontend depth initialization has no current observation"; return false; }
    }
    for(const auto& reference:batch.seedAnchors) {
        if(!currentViews.count(reference.id)) { error="frontend seed reference change has no current support"; return false; }
    }
    for(const auto& landmark:batch.landmarks) {
        const bool current=landmark.anchor.frameId==id.value() || currentViews.count(landmark.id)!=0;
        if(!current) { error="frontend track has no current observation"; return false; }
    }
    if(T_WB && !ParameterBlock::pose(BlockKey::pose(id),*T_WB,id).valid(&error)) return false;
    const auto copyStarted=std::chrono::steady_clock::now();
    std::optional<SlidingWindowManager> isolated;
    if(!disposable) isolated.emplace(window_);
    auto& staged=isolated?*isolated:window_;
    const auto applyStarted=std::chrono::steady_clock::now();
    if(T_WB) staged.graph_.blocks.at(BlockKey::pose(id)).value=ParameterBlock::pose(BlockKey::pose(id),*T_WB,id).value;
    const auto lidar=staged.epochs().at(id).lidar;
    // Health changes and all promoted/added tracks share one activation sweep.
    // This is still a private candidate; every error discards all its mutations.
    staged.deferPendingActivation_=true;
    if(!staged.setHealth(id,visual,lidar) || !staged.setKeyframe(id,keyframe)
        || !staged.applyVisualUpdatesImpl(batch,error)) return false;
    staged.deferPendingActivation_=false; staged.activatePending();
    const auto validationStarted=std::chrono::steady_clock::now();
    if(!staged.valid(error)) return false;
    const auto complete=std::chrono::steady_clock::now();
    size_t rematured=0;
    for(const auto& initialization:batch.initializations)
        if(staged.landmarks().find(initialization.id)->initializationCount>1) ++rematured;
    const auto ms=[](auto a,auto b) { return std::chrono::duration<double,std::milli>(b-a).count(); };
    if(VLOG_IS_ON(1) || id.value()%30==0 || ms(copyStarted,complete)>20)
        LOG(INFO)<<"[Timing][FrontendCommit] frame="<<id.value()<<" copy_ms="<<ms(copyStarted,applyStarted)
            <<" apply_ms="<<ms(applyStarted,validationStarted)<<" validate_ms="<<ms(validationStarted,complete)
            <<" landmarks="<<staged.landmarks().size()<<" observations="<<staged.landmarks().observations().size()
            <<" promoted="<<batch.initializations.size()<<" rematured="<<rematured
            <<" seed_anchor_updates="<<batch.seedAnchors.size()<<" outer_checkpoint="<<disposable<<" transaction=accepted";
    if(isolated) window_=std::move(*isolated);
    else checkedBefore_=window_.nextFactorId_;
    if(VLOG_IS_ON(1)) {
      const auto logPromotion=[&](LandmarkId landmarkId) {
        const auto& point=*window_.landmarks().find(landmarkId);
        LOG(INFO)<<"[LandmarkLifecycle] frame="<<id.value()<<" landmark="<<landmarkId.value()
            <<" action="<<(point.initializationCount>1?"remature":"mature")<<" anchor="<<point.anchor.frameId
            <<" camera="<<point.anchor.cameraIndex<<" initializations="<<point.initializationCount
            <<" resets="<<point.resetCount<<" demotions="<<point.demotionCount<<" transaction=frontend_accepted";
      };
      for(const auto& initialization:batch.initializations) logPromotion(initialization.id);
      for(const auto& landmark:batch.landmarks) if(landmark.inverseDepth) logPromotion(landmark.id);
    }
    return true;
}
std::shared_ptr<const BackendSnapshot> FixedLagBackend::makeSnapshot(uint64_t revision) const {
    // Copy accepted surviving states and matching calibration. No raw optimization
    // pointers escape, so readers cannot observe writes during the next transaction.
    auto snapshot=std::make_shared<BackendSnapshot>(); snapshot->revision=revision;
    const auto gravity=window_.graph().blocks.find(BlockKey::gravityDirection());
    if(gravity!=window_.graph().blocks.end()) {snapshot->estimatesGravityDirection=true;snapshot->gravityDirection=gravity->second.value;}
    snapshot->states.reserve(window_.order().size());
    for (auto id:window_.order()) snapshot->states.push_back(*window_.estimate(id));
    for (const auto& p:window_.graph().blocks) if (p.first.isCalibration()) snapshot->calibration.emplace(p.first,p.second.value);
    // Many points share one anchor camera. Resolve its accepted pose only
    // once per snapshot, and obtain the timed bearing from the exported view.
    const auto& store=window_.landmarks();
    const auto& graph=window_.graph();
    const auto td=graph.blocks.find({BlockKind::CameraTimeOffset,0});
    std::map<std::pair<uint64_t,size_t>,kinematics::Transformation> cameras;
    snapshot->landmarks.reserve(store.size());
    for(const auto& item:store.landmarks()) {
        auto& estimate=snapshot->landmarks.emplace_back();
        const auto& meta=item.second;
        estimate.metadata=meta;
        const auto& keys=store.ofLandmark(item.first);
        estimate.observations.reserve(keys.size());
        const WindowObservation* anchor=nullptr;
        for(const auto& key:keys) {
            const auto* view=store.find(key);
            if(!view) throw std::runtime_error("missing snapshot observation");
            estimate.observations.push_back(*view);
            if(key==meta.anchor) anchor=view;
        }
        if(!meta.initialized) continue;
        const double rho=graph.blocks.at({BlockKind::Landmark,item.first.value()}).value[0];
        if(!anchor || !(rho>0)) throw std::runtime_error("invalid snapshot landmark");
        const auto camera=cameras.try_emplace(std::make_pair(meta.anchor.frameId,meta.anchor.cameraIndex));
        auto& pose=camera.first->second;
        std::string error;
        if(camera.second && !window_.frames_.cameraPose(graph,StateId(meta.anchor.frameId),meta.anchor.cameraIndex,pose,error))
            throw std::runtime_error(error);
        const double dt=td==graph.blocks.end()?0.:anchor->referenceTimeOffset-td->second.value[0];
        estimate.inverseDepth=rho;
        estimate.pointWorld=pose.C()*(timeBearing(meta.anchorBearing,anchor->bearingVelocity,dt)/rho)+pose.r();
        if(!estimate.pointWorld->allFinite()) throw std::runtime_error("non-finite snapshot landmark");
    }
    if (!window_.order().empty()) {
        const auto& e=window_.epochs().at(window_.order().back());
        snapshot->imuOnly=e.visual==SensorHealth::Invalid && e.lidar==SensorHealth::Invalid;
    }
    return snapshot;
}
// 主后端事务入口：求解、验收与可能的窗口裁剪属于同一次候选更新；
// 调用者应以报告 accepted/快照版本判断是否提交，不能把 Ceres 返回视作提交完成。
StepReport FixedLagBackend::step(std::optional<MarginalizationPolicy> policy,
    const CalibrationUpdatePolicy& calibration, const SolutionValidator& validator, const MapCommitGates& gates,
    const LandmarkReanchorHook& reanchor, const SolveBudget& budget) {
    StepReport out; out.snapshot=snapshot();
    if (!window_.size()) { out.message="empty backend window"; return out; }
    const auto inputValidationStarted=std::chrono::steady_clock::now();
    // Validation and checkpoint construction both read the same immutable
    // window. Join before any mutation (including calibration permissions).
    std::optional<ComputeBudget> validationQuota;
    JoinedTask<bool> validation;
    const bool parallelWindow=budget.allowOnlineSchur && budget.numThreads.value_or(options_.numThreads)>1 &&
        window_.graph_.factors.size()>=512;
    // Each accepted frontend batch already checked every reverse index
    // and old dependency. Recheck values, the prior and newly appended rows
    // once. Recovery, external calls and topology edits use the full audit.
    const auto firstUnchecked=std::exchange(checkedBefore_,FactorId{});
    out.incrementalValidation=firstUnchecked && budget.allowOnlineSchur && !reanchor;
    if(out.incrementalValidation) {
        if(!window_.graph_.validFrom(firstUnchecked,&out.message)) return out;
    } else if(parallelWindow) {
        try {
            validationQuota.emplace(2);
            if(validationQuota->threads()>1) validation=numericWorkers().submit([this,&out]{return window_.valid(out.message);});
        } catch(const std::system_error&) {} // resource pressure: validate inline
    }
    if(!out.incrementalValidation && !validation.valid() && !window_.valid(out.message)) return out;
    const auto checkpointStarted=std::chrono::steady_clock::now();
    // 检查点包括前端已经提交的帧/预测/测量；这里失败只撤销本次后端尝试，
    // 不会把输入提交倒退掉，调用者可修复或补充测量后重试同一 epoch。
    // Keep immutable dependencies, sensor measurements and observation
    // indexes in-place. Only the private online path can guarantee that no
    // other writer or reanchor callback edits the graph during this step.
    WindowJournal journal;
    out.journaled=budget.allowOnlineSchur && !reanchor && window_.nextFactorId_ &&
        !options_.autoReanchorLandmarks && !options_.vinsLandmarkMigration;
    auto* log=out.journaled?&journal:nullptr;
    std::vector<FactorUndo> undo;
    const auto& input=window_.graph_;
    if(log) {
        log->firstNew=window_.nextFactorId_;
        log->audit=(revision_+1)%64==0;
        undo.reserve(input.factors.size());
        for(const auto& [id,f]:input.factors) undo.push_back({f.lifecycle,f.cost,f.reason});
    }
    BackendGraph savedGraph=log?BackendGraph{input.blocks,{},input.prior}:input;
    SlidingWindowManager checkpoint(window_,std::move(savedGraph),LandmarkStore{},FrameStore(window_.frames_));
    out.checkpointMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-checkpointStarted).count();
    if(validation.valid() && !validation.get()) return out;
    validationQuota.reset();
    // Charge only non-overlapping validation time to the step breakdown.
    out.inputValidationMs=std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-inputValidationStarted).count()-out.checkpointMs;
    bool landmarksSaved=false;
    std::optional<ComputeBudget> backupQuota;
    JoinedTask<LandmarkStore> savedLandmarks;
    // The checkpoint includes already-staged measurements/predictions. Failure rolls
    // back this attempt, not input submission; the caller can repair/retry the same epoch.
    const auto rollback=[&](const std::string& text) {
        if(savedLandmarks.valid()) savedLandmarks.wait();
        if(log) {
            log->restore(window_.graph_,window_.landmarks_);
            auto saved=undo.begin();
            for(auto& [id,f]:window_.graph_.factors) {
                f.lifecycle=saved->lifecycle;
                f.cost=std::move(saved->cost);
                f.reason.swap(saved->reason);
                ++saved;
            }
            checkpoint.graph_.factors.swap(window_.graph_.factors);
        }
        if(!landmarksSaved) checkpoint.landmarks_=std::move(window_.landmarks_);
        window_=std::move(checkpoint); out.message=text; out.solve.accepted=false;
        out.solve.termination=SolveTermination::Failure; out.solve.unrefittedOutliers=0; out.mapCandidate.reset();
        out.retiredState.reset(); out.retiredVisualPoints.clear(); out.optimizedVisualHistory.clear(); out.rejectedVisualObservations.clear(); return out;
    };
    const auto& newest=window_.epochs().at(window_.order().back());
    const bool scoped=budget.latestTwoPoseVelocityOnly;
    if(scoped && budget.conditionOnHistory) {
        out.message="conflicting motion update strategies";return out;
    }
    if(scoped && (!window_.canOptimizeLatestTwo() ||
        (policy && *policy!=MarginalizationPolicy::MARGIN_SECOND_NEW))) {
        out.message="two-frame solve requires a redundant epoch and a replayable IMU bridge";
        return out;
    }
    const StateId penultimate=scoped?window_.order()[window_.size()-2]:StateId{};
    bool connected=false, nativeImuTail=false;
    const BlockKey newestPose=BlockKey::pose(newest.id);
    // Sensor packets may arrive independently. Do not publish an unconstrained latest
    // prediction just because older epochs still have enough residuals to run Ceres.
    for (const auto& item:window_.graph_.factors) {
        const auto& f=item.second;
        if(!f.participates()) continue;
        if(f.imuReplay && f.keys[2]==newestPose) { connected=true; nativeImuTail=true; break; }
        if(!connected) connected=std::find(f.keys.begin(),f.keys.end(),newestPose)!=f.keys.end();
    }
    const bool checkInertialTail=!policy && nativeImuTail && newest.visual==SensorHealth::Invalid
        && newest.lidar==SensorHealth::Invalid;
    if (window_.graph_.prior) for (auto k:window_.graph_.prior->keys()) connected=connected || k==newestPose;
    // 最新 pose 必须有活动约束或先验连接；旧窗口仍有足够残差并不能证明最新预测已被观测约束。
    if (!connected) { out.message="latest epoch pose has no active constraint; awaiting measurements"; return out; }
    try {
        // Compute permission decisions from one immutable graph view, before changing any constant flags.
        // 先在同一未修改视图上计算标定解冻许可，再统一设置 constant。
        // 健康合格只是必要条件，还需调用者 calibration 策略允许；不同传感器依据各自测量归属判断。
        std::map<BlockKey,bool> allow;
        const auto& order=window_.order();
        const auto recent=order.end()-std::min<size_t>(4,order.size());
        // A virtual cloud closes at the next epoch and belongs to its own
        // earlier anchor. Its health is independent of the newest image.
        const bool lidarHealthy=std::any_of(recent,order.end(),[&](StateId id) {
            return window_.epochs().at(id).lidar==SensorHealth::Valid;
        });
        for (const auto& item:window_.graph_.blocks) if (!scoped && item.first.isCalibration()) {
            const bool camera=item.first.kind==BlockKind::CameraExtrinsic || item.first.kind==BlockKind::CameraTimeOffset;
            const bool healthy=camera?newest.visual==SensorHealth::Valid:lidarHealthy;
            allow[item.first]=healthy && calibration && calibration(item.first,window_.graph_);
        }
        for (const auto& item:allow) window_.graph_.blocks.at(item.first).constant=!item.second;
        // NIS gating may remove the latest pose's last constraint. Check connectivity
        // again at the final candidate, then invoke the application's stronger quality gate.
        const SolutionValidator validateConnected=[&](const BackendGraph& graph,std::string& reason) {
            bool constrained=false;
            for (const auto& item:graph.factors) if (item.second.participates()) {
                const auto& keys=item.second.keys;
                if(std::find(keys.begin(),keys.end(),newestPose)!=keys.end()) { constrained=true; break; }
            }
            if (graph.prior) for (auto k:graph.prior->keys()) constrained=constrained || k==newestPose;
            if (!constrained) { reason="latest epoch lost all pose constraints after NIS gating"; return false; }
            return !validator || validator(graph,reason);
        };
        const auto imuDiagnostics=[&](const char* phase) {
            if(!VLOG_IS_ON(1) && newest.id.value()%30!=0) return;
            if(std::string(phase)=="post_solve" && window_.graph_.prior) {
                const auto& prior=*window_.graph_.prior; std::vector<const double*> parameters;
                for(auto key:prior.keys()) parameters.push_back(window_.graph_.blocks.at(key).value.data());
                std::vector<MarginalizationPrior::BlockDiagnostic> blocks; double frozen=0,total=0;
                if(prior.diagnose(parameters.data(),blocks,frozen,total)) {
                    LOG(INFO)<<"[PriorResidual] frame="<<newest.id.value()<<" frozen_norm="<<frozen
                        <<" total_norm="<<total<<" components="<<prior.num_residuals()
                        <<" cross_terms_retained=1";
                    for(const auto& d:blocks) LOG(INFO)<<"[PriorBlock] frame="<<newest.id.value()
                        <<" kind="<<int(d.key.kind)<<" id="<<d.key.id<<" contribution_norm="<<d.contributionNorm
                        <<" reference_gradient_norm="<<d.referenceGradientNorm
                        <<" translation_delta_m="<<d.translationDelta<<" rotation_delta_rad="<<d.rotationDelta
                        <<" velocity_delta_mps="<<d.velocityDelta<<" gyro_bias_delta="<<d.gyroBiasDelta
                        <<" accel_bias_delta="<<d.accelBiasDelta;
                }
            }
            FactorId worst=0; double largest=-1; factor::BodyImuDiagnostics original;
            for(const auto& item:window_.graph_.factors) {
                const auto& f=item.second;
                if(f.kind!=FactorKind::Imu || f.lifecycle!=FactorLifecycle::Active || !f.imuReplay) continue;
                if(!f.solveEnabled) {
                    LOG(INFO)<<"[ImuIntervalSuppressed] frame="<<newest.id.value()<<" phase="<<phase<<" factor="<<f.id
                        <<" from="<<f.keys[0].id<<" to="<<f.keys[2].id
                        <<" dt_s="<<(f.imuReplay->end-f.imuReplay->start).toSec()
                        <<" samples="<<f.imuReplay->samples.size()<<" raw_complete="<<f.imuReplay->completeSamples
                        <<" max_duration_s="<<options_.maxImuIntervalSeconds;
                    continue;
                }
                std::vector<const double*> x;
                for(auto key:f.keys) x.push_back(window_.graph_.blocks.at(key).value.data());
                factor::BodyImuDiagnostics d;
                if(!factor::diagnoseBodyImu(*f.cost,x.data(),d)) continue;
                if(d.nis>largest) { worst=f.id; largest=d.nis; original=d; }
                LOG(INFO)<<"[ImuResidual] frame="<<newest.id.value()<<" phase="<<phase<<" factor="<<f.id
                    <<" from="<<f.keys.front().id<<" to="<<f.keys[2].id<<" dt_s="<<d.duration<<" nis="<<d.nis
                    <<" position_m="<<d.physical.segment<3>(0).norm()<<" rotation_2qvec="<<d.physical.segment<3>(3).norm()
                    <<" velocity_mps="<<d.physical.segment<3>(6).norm()<<" gyro_bias_difference="<<d.physical.segment<3>(9).norm()
                    <<" accel_bias_difference="<<d.physical.segment<3>(12).norm()
                    <<" reference_delta_bg="<<d.deltaGyroBias<<" reference_delta_ba="<<d.deltaAccelBias;
                VLOG(1)<<"[ImuCovariance] frame="<<newest.id.value()<<" factor="<<f.id<<" dt_s="<<d.duration
                    <<" position_sigma_norm_m="<<std::sqrt(std::max(0.0,d.covariance.block<3,3>(0,0).trace()))
                    <<" rotation_sigma_norm_rad="<<std::sqrt(std::max(0.0,d.covariance.block<3,3>(3,3).trace()))
                    <<" velocity_sigma_norm_mps="<<std::sqrt(std::max(0.0,d.covariance.block<3,3>(6,6).trace()));
            }
            if(worst && std::string(phase)=="post_solve") try {
                // Independent full replay of the worst retained interval at the
                // accepted left bias. Diagnostic only: never alter the objective
                // after acceptance or mutate a cost shared with a checkpoint.
                const auto& f=window_.graph_.factors.at(worst);
                const auto first=window_.estimate(StateId(f.keys[0].id)),last=window_.estimate(StateId(f.keys[2].id));
                if(!first || !last) return;
                const auto replay=factor::makeBodyImuFactor(f.imuReplay->samples,*f.imuReplay->parameters,*first,*last);
                std::vector<const double*> x;
                for(auto key:f.keys) x.push_back(window_.graph_.blocks.at(key).value.data());
                factor::BodyImuDiagnostics fresh;
                if(!factor::diagnoseBodyImu(*replay,x.data(),fresh)) return;
                LOG(INFO)<<"[ImuReplayCheck] frame="<<newest.id.value()<<" factor="<<worst
                    <<" from="<<first->id.value()<<" to="<<last->id.value()<<" dt_s="<<fresh.duration
                    <<" stored_nis="<<original.nis<<" fresh_nis="<<fresh.nis
                    <<" position_difference_m="<<(fresh.physical.head<3>()-original.physical.head<3>()).norm()
                    <<" velocity_difference_mps="<<(fresh.physical.segment<3>(6)-original.physical.segment<3>(6)).norm()
                    <<" covariance_relative_change="<<(fresh.covariance-original.covariance).norm()/std::max(1e-30,original.covariance.norm())
                    <<" velocity_sigma_norm_mps="<<std::sqrt(std::max(0.0,fresh.covariance.block<3,3>(6,6).trace()));
                // Sample expensive derivative/time-sensitivity audits only in the
                // diagnostic region or on a statistically strained retained edge.
                // No accepted factor, state, calibration or FEJ reference is edited.
                const bool watched=newest.id.value()==840 || newest.id.value()==1920;
                if(newest.id.value()%30==0 && (newest.id.value()==300 || watched || original.nis>30)) {
                    const auto auditStarted=std::chrono::steady_clock::now();
                    factor::BodyImuJacobianCheck check;
                    const bool evaluated=factor::checkBodyImuJacobians(*f.cost,x.data(),check);
                    LOG(INFO)<<"[ImuJacobianCheck] frame="<<newest.id.value()<<" factor="<<worst
                        <<" evaluated="<<evaluated<<" columns="<<check.columns<<" failed_columns="<<check.failedColumns
                        <<" max_scaled_error="<<check.maxScaledError<<" max_absolute_error="<<check.maxAbsoluteError
                        <<" worst_block="<<check.worstBlock<<" worst_column="<<check.worstColumn
                        <<" atol=1e-6 rtol=1e-6";
                    const auto& samples=f.imuReplay->samples;
                    double maxGap=0;
                    for(size_t i=1;i<samples.size();++i)
                        if(samples[i-1].timeStamp<last->timestamp && samples[i].timeStamp>first->timestamp)
                            maxGap=std::max(maxGap,(samples[i].timeStamp-samples[i-1].timeStamp).toSec());
                    LOG(INFO)<<"[ImuIntervalCheck] frame="<<newest.id.value()<<" factor="<<worst
                        <<" start_ns="<<first->timestamp.toNSec()<<" end_ns="<<last->timestamp.toNSec()
                        <<" samples="<<samples.size()<<" max_gap_s="<<maxGap
                        <<" left_bracket_s="<<(first->timestamp-samples.front().timeStamp).toSec()
                        <<" right_bracket_s="<<(samples.back().timeStamp-last->timestamp).toSec();
                    for(const auto& endpoint:{*first,*last}) {
                        const auto frame=window_.frames().measurements(endpoint.id); if(!frame) continue;
                        for(size_t camera=0;camera<frame->numFrames();++camera)
                            if(const auto& timing=frame->imageTiming(camera))
                                LOG(INFO)<<"[ImuImageTiming] frame="<<newest.id.value()<<" factor="<<worst
                                    <<" endpoint="<<endpoint.id.value()<<" camera="<<camera
                                    <<" node_ns="<<endpoint.timestamp.toNSec()<<" image_ns="<<timing->originalTimestamp.toNSec()
                                    <<" image_offset_ns="<<timing->offsetNs<<" intra_bundle_compensation=0";
                    }
                    for(int sign:{-1,1}) {
                        auto a=*first,b=*last;
                        const Duration shift(0.001);
                        if(sign<0) { a.timestamp=a.timestamp-shift; b.timestamp=b.timestamp-shift; }
                        else { a.timestamp=a.timestamp+shift; b.timestamp=b.timestamp+shift; }
                        std::string reason;
                        if(!factor::validImuInterval(samples,a.timestamp,b.timestamp,reason,f.imuReplay->parameters->max_sample_gap)) {
                            LOG(INFO)<<"[ImuTimeSensitivity] frame="<<newest.id.value()<<" factor="<<worst
                                <<" shift_s="<<sign*0.001<<" evaluated=0 reason=insufficient_raw_bracket"; continue;
                        }
                        const auto shifted=factor::makeBodyImuFactor(samples,*f.imuReplay->parameters,a,b);
                        factor::BodyImuDiagnostics d;
                        const bool ok=factor::diagnoseBodyImu(*shifted,x.data(),d);
                        LOG(INFO)<<"[ImuTimeSensitivity] frame="<<newest.id.value()<<" factor="<<worst
                            <<" shift_s="<<sign*0.001<<" evaluated="<<ok<<" shifted_nis="<<d.nis
                            <<" reference_nis="<<fresh.nis<<" fixed_states=1";
                    }
                    if(watched) {
                        for(const auto& state:{*first,*last}) {
                            const auto& q=state.T_WB.q(); const auto& p=state.T_WB.r(); const auto& sb=state.speedBias;
                            LOG(INFO)<<std::setprecision(17)<<"[ImuAuditState] frame="<<newest.id.value()<<" id="<<state.id.value()
                                <<" timestamp_ns="<<state.timestamp.toNSec()<<" px="<<p.x()<<" py="<<p.y()<<" pz="<<p.z()
                                <<" qx="<<q.x()<<" qy="<<q.y()<<" qz="<<q.z()<<" qw="<<q.w()
                                <<" vx="<<sb[0]<<" vy="<<sb[1]<<" vz="<<sb[2]
                                <<" bgx="<<sb[3]<<" bgy="<<sb[4]<<" bgz="<<sb[5]
                                <<" bax="<<sb[6]<<" bay="<<sb[7]<<" baz="<<sb[8]<<" stage=post_solve_pre_schur";
                        }
                        LOG(INFO)<<std::setprecision(17)<<"[ImuAuditReference] frame="<<newest.id.value()<<" factor="<<worst
                            <<" bgx="<<original.referenceBias[0]<<" bgy="<<original.referenceBias[1]<<" bgz="<<original.referenceBias[2]
                            <<" bax="<<original.referenceBias[3]<<" bay="<<original.referenceBias[4]<<" baz="<<original.referenceBias[5];
                        for(int row=0;row<15;++row) {
                            std::ostringstream values; values<<std::setprecision(17);
                            for(int column=0;column<15;++column) { if(column) values<<','; values<<original.covariance(row,column); }
                            LOG(INFO)<<"[ImuAuditCovariance] frame="<<newest.id.value()<<" factor="<<worst<<" row="<<row<<" values="<<values.str();
                        }
                        // Marginal 3D NIS values use covariance SUBMATRICES.
                        // They cannot be summed to obtain the correlated 15D NIS.
                        const char* groups[]{"position","rotation_2qvec","velocity","gyro_bias","accel_bias"};
                        for(int i=0;i<5;++i) {
                            const Eigen::Matrix3d covariance=fresh.covariance.block<3,3>(3*i,3*i);
                            const Eigen::Vector3d error=fresh.physical.segment<3>(3*i);
                            Eigen::LDLT<Eigen::Matrix3d> ldlt(covariance);
                            const bool valid=ldlt.info()==Eigen::Success && (ldlt.vectorD().array()>0).all();
                            const double marginal=valid?error.dot(ldlt.solve(error)):std::numeric_limits<double>::quiet_NaN();
                            LOG(INFO)<<"[ImuConflict] frame="<<newest.id.value()<<" factor="<<worst<<" group="<<groups[i]
                                <<" evaluated="<<valid<<" marginal_nis="<<marginal<<" sigma_norm="<<std::sqrt(std::max(0.0,covariance.trace()))
                                <<" error_x="<<error.x()<<" error_y="<<error.y()<<" error_z="<<error.z()<<" additive=0";
                        }
                        const auto balance=optimizer_.constraintGradients(window_.graph_,f.keys);
                        if(!balance.success) LOG(WARNING)<<"[ConstraintBalance] frame="<<newest.id.value()<<" evaluated=0 reason="<<balance.message;
                        else {
                            const char* kinds[]{"visual","imu","lidar","prior","other"};
                            for(size_t block=0;block<balance.keys.size();++block) {
                                const int offset=balance.offsets[block],size=balance.sizes[block];
                                const char* poseGroups[]{"translation","rotation"};
                                const char* sbGroups[]{"velocity","gyro_bias","accel_bias"};
                                for(int component=0;component<size/3;++component) {
                                    const Eigen::Vector3d imuGradient=balance.gradients[1].segment<3>(offset+3*component);
                                    Eigen::Vector3d sum=Eigen::Vector3d::Zero();
                                    for(const auto& g:balance.gradients) sum+=g.segment<3>(offset+3*component);
                                    for(size_t category=0;category<balance.gradients.size();++category) if(balance.factors[category]) {
                                        const Eigen::Vector3d g=balance.gradients[category].segment<3>(offset+3*component);
                                        const double scale=g.norm()*imuGradient.norm();
                                        LOG(INFO)<<"[ConstraintBalance] frame="<<newest.id.value()<<" evaluated=1 factor="<<worst
                                            <<" block_kind="<<int(balance.keys[block].kind)<<" id="<<balance.keys[block].id
                                            <<" group="<<(size==6?poseGroups[component]:sbGroups[component])<<" kind="<<kinds[category]
                                            <<" incident_factors_total="<<balance.factors[category]<<" gradient_norm="<<g.norm()
                                            <<" cosine_with_imu="<<(scale>1e-30?g.dot(imuGradient)/scale:0)
                                            <<" cosine_defined="<<(scale>1e-30)<<" total_gradient_norm="<<sum.norm()
                                            <<" chart=current_left_tangent robust_weighted=1";
                                    }
                                }
                            }
                        }
                    }
                    LOG(INFO)<<"[Timing][ImuAudit] frame="<<newest.id.value()<<" elapsed_ms="
                        <<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-auditStarted).count();
                }
            } catch(const std::exception& e) {
                LOG(WARNING)<<"[ImuReplayCheck] diagnostic replay failed; factor="<<worst<<" reason="<<e.what();
            }
        };
        if(!scoped) imuDiagnostics("pre_refresh");
        const auto refreshStarted=std::chrono::steady_clock::now();
        size_t refreshed=0;
        for(auto& item:window_.graph_.factors) {
            auto& f=item.second;
            if(f.kind!=FactorKind::Imu || !f.participates() || !f.imuReplay) continue;
            if(scoped && std::none_of(f.keys.begin(),f.keys.end(),[&](BlockKey key) {
                return key==newestPose || key==BlockKey::pose(penultimate);
            })) continue;
            const auto first=window_.estimate(StateId(f.keys.front().id)),last=window_.estimate(StateId(f.keys[2].id));
            if(!first || !last) return rollback("native IMU refresh endpoint missing");
            // Match the legacy gyro repropagation threshold. Accelerometer drift
            // also invalidates a first-order bias approximation on long-lived edges.
            if(factor::bodyImuNeedsRefresh(*f.cost,first->speedBias,0.0003,0.02)) {
                f.cost=factor::makeBodyImuFactor(f.imuReplay->samples,*f.imuReplay->parameters,*first,*last); ++refreshed;
            }
        }
        const double refreshMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-refreshStarted).count();
        const auto* visualObservations=budget.collectCameraLandmarkCounts?&window_.landmarks():nullptr;
        if(budget.conditionOnHistory && order.size()<3)
            return rollback("conditional motion update requires an inertial history");
        const auto saveStarted=std::chrono::steady_clock::now();
        if(!log && parallelWindow && window_.landmarks_.size()>=128) {
            try {
                backupQuota.emplace(2);
                if(backupQuota->threads()>1) savedLandmarks=numericWorkers().submit([this]{ return window_.landmarks_; });
            } catch(const std::system_error&) {}
        }
        if(!log && !savedLandmarks.valid()) {
            checkpoint.landmarks_=window_.landmarks_;
            landmarksSaved=true;
        }
        out.checkpointMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-saveStarted).count();
        if(scoped) out.solve=optimizer_.optimizeLatestTwo(window_.graph_,budget,visualObservations,penultimate,newest.id);
        else if(budget.conditionOnHistory) {
            // Condition on previously optimized structure and trajectory. The new
            // scan belongs to the previous epoch, so both terminal states move.
            // Restore every constant flag before forming the full marginal prior.
            const auto anchor=order[order.size()-2];
            std::vector<ParameterBlock*> frozen;
            for(auto& item:window_.graph_.blocks) {
                const auto key=item.first;
                if(key.isState() && (key.id==anchor.value() || key.id==newest.id.value())) continue;
                if(!item.second.constant) {
                    frozen.push_back(&item.second);
                    item.second.constant=true;
                }
            }
            out.solve=optimizer_.optimizeImpl(window_.graph_,validateConnected,budget,false,visualObservations,newest.id);
            for(auto* block:frozen) block->constant=false;
        } else out.solve=optimizer_.optimizeImpl(window_.graph_,validateConnected,budget,false,visualObservations,newest.id);
        // Join before any topology edit. The rollback path also waits if
        // a callback throws while the read-only copy is in flight.
        if(savedLandmarks.valid()) {
            const auto joinStarted=std::chrono::steady_clock::now();
            checkpoint.landmarks_=savedLandmarks.get();
            landmarksSaved=true;
            out.checkpointMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-joinStarted).count();
        }
        backupQuota.reset();
        out.solve.refreshedImuFactors=refreshed;
        out.solve.imuRefreshMs=refreshMs;
        if (!out.solve.accepted) return rollback(out.solve.message);
        const auto& imuStats=out.solve.postSolveResiduals[1];
        if(budget.maxWindowImuMedianNis>0 && out.solve.residualStatisticsValid && imuStats.factors>=3
            && imuStats.medianNis>budget.maxWindowImuMedianNis) {
            // Refuse to absorb an inconsistent window into the next frozen prior.
            // A retry may still recover with a different solver / calibration policy.
            std::ostringstream reason;
            reason<<"IMU window median NIS "<<imuStats.medianNis<<" exceeds "<<budget.maxWindowImuMedianNis
                <<" over "<<imuStats.factors<<" active factors";
            out.solve.retryable=true;
            out.solve.message=reason.str();
            return rollback(out.solve.message);
        }
        if(budget.conditionOnHistory && (!imuStats.factors || imuStats.maxNis>60.0))
            return rollback("conditional motion update requires consistent IMU edges");
        if(scoped && !validateConnected(window_.graph_,out.message)) return rollback(out.message);
        if(!scoped) imuDiagnostics("post_solve");
        const auto maintenanceStarted=std::chrono::steady_clock::now();
        window_.collectTerminalFactors(&out.rejectedVisualObservations,log);
        // Eviction performs the final dependency validation on its private
        // candidate. Without eviction this is the publication boundary check.
        if(!window_.needsMarginalization() && !window_.valid(out.message)) return rollback(out.message);
        if(options_.exportVisualHistory) for(const auto& item:window_.landmarks().landmarks()) {
            const auto point=window_.landmark(item.first);
            if(point) out.optimizedVisualHistory.push_back(*point);
        }
        const auto outgoingStarted=std::chrono::steady_clock::now();
        out.maintenanceMs=std::chrono::duration<double,std::milli>(outgoingStarted-maintenanceStarted).count();
        std::optional<StateEstimate> retired;
        std::map<LandmarkId,MapPoint> outgoingVisual;
        // Topology changes follow numeric acceptance. Save the outgoing final estimate
        // before deleting its buffers; a failed Schur step rolls back the numeric solve too.
        if (window_.needsMarginalization()) {
            const auto selected=policy?*policy:window_.choosePolicy();
            const auto id=selected==MarginalizationPolicy::MARGIN_OLD?window_.order().front():window_.order()[window_.size()-2];
            retired=window_.estimate(id); // Final accepted values, before erasing buffers.
            for(const auto& item:window_.landmarks().landmarks()) if(item.second.anchor.frameId==id.value()) {
                const auto point=window_.landmark(item.first);
                if(!point || !point->pointWorld) continue;
                uint64_t latest=0;
                for(const auto& observation:point->observations) latest=std::max(latest,observation.key.frameId);
                const auto& p=*point->pointWorld;
                outgoingVisual.emplace(item.first,MapPoint(item.first.value(),Eigen::Vector4d(p.x(),p.y(),p.z(),1),item.second.quality,latest));
            }
            const auto marginalizationStarted=std::chrono::steady_clock::now();
            out.outgoingMs=std::chrono::duration<double,std::milli>(marginalizationStarted-outgoingStarted).count();
            // 边缘化仍在本次求解事务内：失败必须回滚已优化数值与拓扑，
            // 仅在成功后才有资格生成退休状态/地图候选并发布新快照。
            out.marginalization=window_.marginalizeImpl(selected,reanchor,true,log);
            out.journalFactors=journal.factors.size()+journal.replacements.size();
            out.journalViews=journal.removed.size()+journal.views.size();
            out.marginalizationMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-marginalizationStarted).count();
            if (!out.marginalization->success) return rollback("marginalization failed: "+out.marginalization->message);
            if(checkInertialTail && (out.marginalization->suppressedImuFactors || out.marginalization->imuMode=="prior_bridge")
                && !hasPoseAnchor(window_.graph_,BlockKey::pose(window_.order().front()),newestPose))
                return rollback("inertial tail disconnected from retained pose history after eviction");
            if(scoped && !validateConnected(window_.graph_,out.message)) return rollback(out.message);
            // SECOND_NEW is a redundancy decision and never emits a normal map candidate.
            // OLD still requires valid LiDAR, keyframe status, and every external map gate.
            if (selected==MarginalizationPolicy::MARGIN_OLD && retired->keyframe
                && retired->lidar==SensorHealth::Valid && gates.passed()) out.mapCandidate=retired;
        }
        // Build the immutable result before publishing a revision; never expose a half-committed state.
        // 最终发布边界：快照中的状态、标定和重力来自同一接受窗口版本。
        // 先验更新、因子移除与窗口裁剪必须已完成，读者不会看到半个事务。
        if (revision_==std::numeric_limits<uint64_t>::max()) return rollback("snapshot revision exhausted");
        const auto snapshotStarted=std::chrono::steady_clock::now();
        auto published=makeSnapshot(revision_+1);
        out.snapshotMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-snapshotStarted).count();
        const auto receiptStarted=std::chrono::steady_clock::now();
        if(out.snapshot) for(const auto& previous:out.snapshot->landmarks) {
            if(!window_.landmarks().find(previous.metadata.id)) out.retiredLandmarks.push_back(previous.metadata.id);
            for(const auto& observation:previous.observations) {
                const auto current=window_.landmarks().find(observation.key);
                if(!current || current->landmark!=observation.landmark) out.removedObservations.push_back(observation.key);
            }
        }
        out.retiredState=retired;
        if(out.marginalization) for(auto id:out.marginalization->retiredLandmarks) {
            const auto point=outgoingVisual.find(id);
            if(point!=outgoingVisual.end()) out.retiredVisualPoints.push_back(point->second);
        }
        out.snapshot=published; out.accepted=true; out.message="accepted";
        out.receiptMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-receiptStarted).count();
        ++revision_;
        // Release/acquire shared_ptr publication makes the fully built immutable value
        // visible to readers without allowing them to traverse the mutable window graph.
        std::atomic_store_explicit(&snapshot_,std::move(published),std::memory_order_release);
        // Retirement is outside the commit boundary. Bound memory even if
        // the allocator is stalled, and never roll back a published revision.
        if(parallelWindow && !log) {
            try {
                if(!checkpointRetirement_.valid() ||
                    checkpointRetirement_.wait_for(std::chrono::seconds(0))==std::future_status::ready) {
                    static TaskPool retirement(1);
                    checkpointRetirement_=retirement.submit([saved=std::move(checkpoint)]() mutable {
                        auto release=std::move(saved); // release here even if the future keeps its callable
                    }).shareOwned();
                }
            } catch(...) {} // thread/allocation failure just retires inline
        }
        return out;
    } catch (const std::exception& e) {
        return rollback(std::string("backend transaction failed: ")+e.what());
    }
}
CalibrationInformation FixedLagBackend::calibrationInformation(bool prior) {
    return optimizer_.calibrationInformation(window_.graph_,prior);
}
} }
