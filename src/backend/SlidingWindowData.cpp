/*
 * 中文阅读导引：SlidingWindowData.cpp
 * 滑窗测量与视觉轨迹事务实现：批量关联、种子建立、深度初始化、因子挂接、退出以及结果导出。
 * 新深度从未初始化种子提升为图中带界 rho；锚点本身隐式定义三维点，其余合格观测才建立残差。
 * 各 Impl 在外层检查点内修改，批次结束统一激活 pending 和验证索引，避免逐特征复制整窗；
 * 已 consumed/Absorbed 的证据受专门规则保护，不能通过普通删除/再绑定绕过历史信息生命周期。
 */
#include "SlidingWindowManager.hpp"
#include "WindowVisualFactor.hpp"
#include "WindowJournal.hpp"
#include <visual/MultiFrame.hpp>
#include <algorithm>
#include <cmath>
#include <common/TaskPool.hpp>
#include <stdexcept>

namespace cgmli { namespace backend {
bool SlidingWindowManager::applyVisualUpdates(const VisualUpdateBatch& batch,std::string& error) {
    // Copy metadata/numeric buffers once; immutable feature payloads and costs remain
    // shared. All helpers below mutate only this private candidate, so a bad index or
    // failed Schur retirement cannot leave half an image's associations installed.
    auto staged=*this;
    if(!staged.applyVisualUpdatesImpl(batch,error) || !staged.valid(error)) return false;
    *this=std::move(staged); return true;
}
// 批量更新顺序遵循数据依赖：移除/退出旧对象，建种子与观测，改种子锚，最后初始化深度。
// 延迟激活 pending，避免尚未完成的中间状态被因子注册看见；外层候选检查点负责整批失败回滚。
bool SlidingWindowManager::applyVisualUpdatesImpl(const VisualUpdateBatch& batch,std::string& error) {
    // Restore on every return/exception; the owner still discards this private
    // checkpoint on failure. Promotion must not rescan the full graph per seed.
    struct PendingGuard {
        bool& flag; bool previous;
        explicit PendingGuard(bool& value):flag(value),previous(value) { flag=true; }
        ~PendingGuard() { flag=previous; }
    };
    bool success=false;
    {
        PendingGuard guard(deferPendingActivation_);
        success=[&]() {
            for(const auto& key:batch.removedObservations) if(!removeObservationImpl(key,error)) return false;
            if(!retireLandmarksImpl(batch.retiredLandmarks,error)) return false;
            for(const auto& point:batch.landmarks) if(!addLandmarkImpl(point.id,point.anchor,std::nullopt,error,point.options)) return false;
            for(const auto& observation:batch.observations) if(!addObservationImpl(observation.landmark,observation.key,error,observation.options)) return false;
            std::set<LandmarkId> changedAnchors;
            for(const auto& point:batch.seedAnchors) {
                if(!changedAnchors.insert(point.id).second) { error="duplicate seed reference update"; return false; }
                if(!reanchorSeedImpl(point.id,point.anchor,error)) return false;
            }
            for(const auto& point:batch.landmarks) if(point.inverseDepth && !initializeLandmarkImpl(point.id,*point.inverseDepth,error)) return false;
            for(const auto& point:batch.initializations) if(!initializeLandmarkImpl(point.id,point.inverseDepth,error)) return false;
            return true;
        }();
    }
    if(success && !deferPendingActivation_) activatePending();
    return success;
}
bool SlidingWindowManager::append(const StateEstimate& prediction,const MultiFrame& frame,std::string& error) {
    return appendMeasurements(prediction,frame,nullptr,error);
}
bool SlidingWindowManager::appendMeasurements(const StateEstimate& prediction,const MultiFrame& frame,
    const ImuMeasurementDeque* imu,std::string& error) {
    // Validate and freeze only the incoming epoch. No historical factors, tracks
    // or priors need to be cloned for an append. Stage the initial rig as well.
    FrameStore staged;
    staged.rigBaselines_=frames_.rigBaselines_;
    staged.rigModels_=frames_.rigModels_;
    staged.insert(EpochNode{prediction.id,prediction.timestamp,prediction.visual,prediction.lidar,prediction.keyframe});
    if(!staged.attach(frame,options_.retainFrameImages,error) ||
       (imu && !staged.attachImu(prediction.id,*imu,options_.maxImuSamplesPerEpoch,error))) return false;
    if(!append(prediction,error)) return false;
    auto& incoming=staged.records_.at(prediction.id);
    auto& attached=frames_.records_.at(prediction.id);
    incoming.referenceCameraTimeOffset=attached.referenceCameraTimeOffset;
    attached=std::move(incoming);
    if(frames_.rigBaselines_.empty()) {
        frames_.rigBaselines_.swap(staged.rigBaselines_);
        frames_.rigModels_.swap(staged.rigModels_);
    }
    return true;
}
bool SlidingWindowManager::attachFrame(const MultiFrame& frame,std::string& error) {
    return frames_.attach(frame,options_.retainFrameImages,error);
}
bool SlidingWindowManager::attachImu(StateId id,const ImuMeasurementDeque& samples,std::string& error) {
    return frames_.attachImu(id,samples,options_.maxImuSamplesPerEpoch,error);
}
LandmarkId SlidingWindowManager::nextLandmarkId() const {
    if(landmarks_.largestId_==std::numeric_limits<uint64_t>::max()) throw std::overflow_error("landmark ID exhausted");
    return LandmarkId(landmarks_.largestId_+1);
}
bool SlidingWindowManager::observationInput(const KeypointIdentifier& key,const ObservationOptions& options,
    WindowObservation& observation,std::string& error) const {
    if(!frames_.observation(key,options.pixelSigma,observation,error)) return false;
    observation.referenceTimeOffset=options.referenceTimeOffset.value_or(frames_.find(StateId(key.frameId))->referenceCameraTimeOffset);
    observation.bearingVelocity=options.bearingVelocity;
    return true; // LandmarkStore::insert validates velocity tangency and finiteness.
}
bool SlidingWindowManager::addLandmark(LandmarkId id,const KeypointIdentifier& anchor,
    std::optional<double> inverseDepth,std::string& error,const ObservationOptions& options) {
    VisualUpdateBatch batch; batch.landmarks.push_back({id,anchor,inverseDepth,options});
    return applyVisualUpdates(batch,error);
}
bool SlidingWindowManager::addLandmarkImpl(LandmarkId id,const KeypointIdentifier& anchor,
    std::optional<double> inverseDepth,std::string& error,const ObservationOptions& options) {
    if(landmarks_.size()>=options_.maxLandmarks || landmarks_.observations_.size()+landmarks_.absorbedKeys_.size()>=options_.maxObservations) {
        error="landmark/observation budget exceeded"; return false;
    }
    WindowObservation measurement;
    if(!observationInput(anchor,options,measurement,error)) return false;
    auto epoch=frames_.epochs_.find(StateId(anchor.frameId));
    if(epoch==frames_.epochs_.end() || epoch->second.visual==SensorHealth::Invalid) { error="anchor camera epoch is invalid"; return false; }
    WindowLandmark landmark; landmark.id=id; landmark.anchor=anchor; landmark.anchorBearing=measurement.bearing;
    landmark.createdFrame=order_.empty()?anchor.frameId:order_.back().value();
    measurement.landmark=id;
    if(!landmarks_.insert(landmark,error) || !landmarks_.insert(measurement,error)) return false;
    if(inverseDepth && !initializeLandmarkImpl(id,*inverseDepth,error)) return false;
    return true;
}
bool SlidingWindowManager::reanchorSeedImpl(LandmarkId id,const KeypointIdentifier& anchor,std::string& error) {
    auto point=landmarks_.landmarks_.find(id);
    const BlockKey rho{BlockKind::Landmark,id.value()};
    const auto view=landmarks_.find(anchor);
    const auto epoch=frames_.epochs_.find(StateId(anchor.frameId));
    const bool priorCoupled=graph_.prior && std::find(graph_.prior->keys().begin(),graph_.prior->keys().end(),rho)!=graph_.prior->keys().end();
    if(point==landmarks_.landmarks_.end() || point->second.initialized || graph_.blocks.count(rho) || priorCoupled
        || epoch==frames_.epochs_.end() || epoch->second.visual==SensorHealth::Invalid
        || !view || view->landmark!=id || view->use!=ObservationUse::TrackingOnly || view->factorId
        || landmarks_.consumed(anchor)) {
        error="seed reference requires a fresh owned observation and no optimized/prior coordinate"; return false;
    }
    // No rho or linearized information is transported. Absorbed observations keep
    // their tombstones and can NEVER become fresh factors through this operation.
    point->second.anchor=anchor; point->second.anchorBearing=view->bearing;
    return true;
}
// 种子提升为成熟逆距离变量：检查 rho 边界与未消费观测，创建唯一图参数，再挂接可用视觉约束。
// 初始化不能使同一历史 bearing 既留在冻结先验又重新作为独立新证据。
bool SlidingWindowManager::initializeLandmarkImpl(LandmarkId id,double rho,std::string& error) {
    // Promotion adds an optimization coordinate, not a synthetic depth observation.
    // Depth/gauge observability still has to come from real multi-view measurements
    // and initialization constraints supplied by the caller.
    auto point=landmarks_.landmarks_.find(id);
    if(point==landmarks_.landmarks_.end() || point->second.initialized || !std::isfinite(rho) || rho<options_.minInverseDepth || rho>options_.maxInverseDepth
        || !graph_.blocks.count({BlockKind::CameraExtrinsic,0})) {
        error="invalid seed/rho or global rig calibration missing"; return false;
    }
    if(options_.vinsLandmarkMigration && !frames_.epochs_.at(StateId(point->second.anchor.frameId)).keyframe) {
        error="mature depth requires a keyframe anchor in VINS migration mode"; return false;
    }
    const BlockKey key{BlockKind::Landmark,id.value()};
    if(graph_.blocks.count(key)) { error="landmark parameter already exists"; return false; }
    const auto anchor=landmarks_.find(point->second.anchor);
    if(!anchor || anchor->use==ObservationUse::Absorbed || landmarks_.consumed(anchor->key)) {
        error="depth initialization requires a fresh, unconsumed anchor"; return false;
    }
    auto block=ParameterBlock::euclidean(key,Eigen::VectorXd::Constant(1,rho),StateId(point->second.anchor.frameId));
    block.lower=Eigen::VectorXd::Constant(1,options_.minInverseDepth);
    block.upper=Eigen::VectorXd::Constant(1,options_.maxInverseDepth);
    graph_.blocks.emplace(key,std::move(block)); point->second.initialized=true;
    ++point->second.initializationCount;
    point->second.lastInitializedFrame=order_.back().value();
    point->second.lastTransitionFrame=order_.back().value();
    // The original anchor ray is the inverse-depth coordinate reference. Other
    // tracked measurements become real S^2 residuals in the same transaction.
    const auto& keys=landmarks_.ofLandmark(id); // Binding costs does not change the landmark's key set.
    for(const auto& observation:keys) if(!(observation==point->second.anchor)
        && landmarks_.find(observation)->use==ObservationUse::TrackingOnly && !landmarks_.consumed(observation)
        && !attachVisualCost(observation,error)) return false;
    if(!deferPendingActivation_) activatePending(); return true;
}
bool SlidingWindowManager::initializeLandmark(LandmarkId id,double rho,std::string& error) {
    VisualUpdateBatch batch; batch.initializations.push_back({id,rho}); return applyVisualUpdates(batch,error);
}
bool SlidingWindowManager::attachVisualCost(const KeypointIdentifier& key,std::string& error) {
    auto& observation=landmarks_.observations_.at(key);
    const auto& point=landmarks_.landmarks_.at(observation.landmark);
    if(observation.use!=ObservationUse::TrackingOnly || landmarks_.consumed(key)) {
        error="measurement is already bound or absorbed into a prior"; return false;
    }
    const auto anchor=landmarks_.find(point.anchor);
    if(!anchor) { error="landmark anchor observation is missing"; return false; }
    FactorRecord factor;
    if(!makeWindowVisualFactor(point,*anchor,observation,frames_,graph_,options_,factor,error)) return false;
    const auto submitted=submitFactor(std::move(factor),true);
    if(submitted.lifecycle!=FactorLifecycle::Active) { error=submitted.message; return false; }
    landmarks_.bind(key,submitted.id); return true;
}
bool SlidingWindowManager::addObservation(LandmarkId id,const KeypointIdentifier& key,std::string& error,
    const ObservationOptions& options) {
    VisualUpdateBatch batch; batch.observations.push_back({id,key,options}); return applyVisualUpdates(batch,error);
}
bool SlidingWindowManager::addObservationImpl(LandmarkId id,const KeypointIdentifier& key,std::string& error,
    const ObservationOptions& options) {
    if(!landmarks_.find(id) || landmarks_.observations_.size()+landmarks_.absorbedKeys_.size()>=options_.maxObservations) {
        error="unknown landmark or observation budget exceeded"; return false;
    }
    WindowObservation observation;
    if(!observationInput(key,options,observation,error)) return false;
    auto epoch=frames_.epochs_.find(StateId(key.frameId));
    if(epoch==frames_.epochs_.end() || epoch->second.visual==SensorHealth::Invalid) { error="observer epoch is invalid"; return false; }
    observation.landmark=id;
    if(!landmarks_.insert(observation,error)) return false;
    auto& point=landmarks_.landmarks_.at(id);
    if(!point.initialized && landmarks_.consumed(point.anchor)) {
        point.anchor=key; point.anchorBearing=observation.bearing;
    }
    if(landmarks_.find(id)->initialized && !attachVisualCost(key,error)) return false;
    return true;
}
bool SlidingWindowManager::removeObservation(const KeypointIdentifier& key,std::string& error) {
    VisualUpdateBatch batch; batch.removedObservations.push_back(key); return applyVisualUpdates(batch,error);
}
bool SlidingWindowManager::removeObservationImpl(const KeypointIdentifier& key,std::string& error) {
    const auto observation=landmarks_.find(key);
    if(!observation) { error="observation not found"; return false; }
    if(landmarks_.find(observation->landmark)->anchor==key) {
        error="cannot erase geometric anchor; retire or reanchor the landmark"; return false;
    }
    if(observation->use==ObservationUse::LiveFactor && !rejectFactor(observation->factorId,"observation removed")) {
        error="observation factor is missing"; return false;
    }
    landmarks_.eraseObservation(key); return true;
}
bool SlidingWindowManager::retireLandmark(LandmarkId id,std::string& error) {
    VisualUpdateBatch batch; batch.retiredLandmarks.push_back(id); return applyVisualUpdates(batch,error);
}
// 成熟路标退出需消去其 rho 并保留对其他状态的信息；清理非线性因子后同步观测 use/consumed 索引。
// 简单擦除路标记录不等于正确完成信息生命周期。
bool SlidingWindowManager::retireLandmarksImpl(const std::vector<LandmarkId>& ids,std::string& error) {
    // Eliminate the requested rho blocks jointly: a previous marginal prior may
    // couple them, so independently deleting residuals or summing separate priors
    // would lose cross information or count historical measurements more than once.
    std::set<BlockKey> eliminated;
    std::set<LandmarkId> unique;
    for(auto id:ids) {
        const auto point=landmarks_.find(id);
        if(!point || !unique.insert(id).second) { error="unknown/duplicate landmark retirement"; return false; }
        if(point->initialized) eliminated.insert({BlockKind::Landmark,id.value()});
    }
    if(!eliminated.empty()) {
        auto result=marginalizer_.compute(graph_,eliminated);
        if(!result.success) { error=result.message; return false; }
        graph_.prior=result.prior;
        for(auto factor:result.consumed) {
            auto event=graph_.factors.at(factor); event.lifecycle=FactorLifecycle::Marginalized;
            event.reason="landmark Schur retirement"; record(event);
            landmarks_.factorRemoved(factor,true); graph_.factors.erase(factor);
        }
        for(auto it=graph_.factors.begin();it!=graph_.factors.end();) {
            bool touches=false; for(auto key:it->second.keys) touches=touches || eliminated.count(key)!=0;
            if(touches) {
                auto event=it->second; event.lifecycle=FactorLifecycle::Rejected; event.reason="landmark retired before activation";
                record(event); it=graph_.factors.erase(it);
            } else ++it;
        }
        for(auto key:eliminated) graph_.blocks.erase(key);
    }
    for(auto id:ids) landmarks_.eraseLandmark(id,landmarks_.find(id)->initialized);
    return true;
}
bool SlidingWindowManager::setLandmarkQuality(LandmarkId id,double quality,int classification) {
    auto point=landmarks_.landmarks_.find(id);
    if(point==landmarks_.landmarks_.end() || !std::isfinite(quality) || quality<0) return false;
    point->second.quality=quality; point->second.classification=classification; return true;
}
// 三维点始终由当前接受图的锚位姿、共享标定、时间补偿 bearing 与 rho 派生，
// 不是 LandmarkStore 中另一份可写 XYZ；这确保输出几何与优化版本一致。
bool SlidingWindowManager::pointWorld(const BackendGraph& graph,const LandmarkStore& store,LandmarkId id,
    Eigen::Vector3d& point,std::string& error) const {
    const auto landmark=store.find(id);
    auto block=graph.blocks.find({BlockKind::Landmark,id.value()});
    if(!landmark || !landmark->initialized || block==graph.blocks.end() || block->second.value.size()!=1
        || block->second.value[0]<=0) { error="landmark is not initialized"; return false; }
    kinematics::Transformation T_WC;
    if(!frames_.cameraPose(graph,StateId(landmark->anchor.frameId),landmark->anchor.cameraIndex,T_WC,error)) return false;
    const auto anchor=store.find(landmark->anchor);
    if(!anchor) { error="anchor observation missing"; return false; }
    auto td=graph.blocks.find({BlockKind::CameraTimeOffset,0});
    const double dt=anchor->referenceTimeOffset-(td==graph.blocks.end()?anchor->referenceTimeOffset:td->second.value[0]);
    const Eigen::Vector3d direction=timeBearing(landmark->anchorBearing,anchor->bearingVelocity,dt);
    point=T_WC.C()*(direction/block->second.value[0])+T_WC.r(); return point.allFinite();
}
std::optional<LandmarkEstimate> SlidingWindowManager::landmark(LandmarkId id) const {
    const auto record=landmarks_.find(id); if(!record) return std::nullopt;
    LandmarkEstimate result; result.metadata=*record;
    if(record->initialized) {
        Eigen::Vector3d point; std::string error;
        if(!pointWorld(graph_,landmarks_,id,point,error)) return std::nullopt;
        result.pointWorld=point; result.inverseDepth=graph_.blocks.at({BlockKind::Landmark,id.value()}).value[0];
    }
    const auto& keys=landmarks_.ofLandmark(id);
    result.observations.reserve(keys.size());
    for(const auto& key:keys) result.observations.push_back(*landmarks_.find(key));
    return result;
}
bool SlidingWindowManager::getLandmark(LandmarkId id,MapPoint2& point) const {
    auto estimate=landmark(id); if(!estimate) return false;
    MapPoint2 result{}; result.id=id; result.point=Eigen::Vector4d::Zero();
    result.isInitialised=estimate->metadata.initialized; result.quality=estimate->metadata.quality;
    result.classification=estimate->metadata.classification;
    if(estimate->pointWorld) { result.point.head<3>()=*estimate->pointWorld; result.point[3]=1; }
    for(const auto& observation:estimate->observations) result.observations.insert(observation.key);
    point=result; return true;
}
std::shared_ptr<const MultiFrame> SlidingWindowManager::exportFrame(StateId id,const kinematics::Transformation& T_SB) const {
    return copyFrame(id,T_SB,options_.retainFrameImages);
}
std::shared_ptr<MultiFrame> SlidingWindowManager::associationFrame(StateId id,const kinematics::Transformation& T_SB) const {
    return copyFrame(id,T_SB,false);
}
std::shared_ptr<MultiFrame> SlidingWindowManager::copyFrame(StateId id,const kinematics::Transformation& T_SB,bool keepImages) const {
    auto source=frames_.measurements(id); if(!source) return nullptr;
    auto result=FrameStore::copyMeasurements(*source,keepImages);
    auto rig=graph_.blocks.find({BlockKind::CameraExtrinsic,0});
    if(rig!=graph_.blocks.end()) {
        // Online T_BR is shared by the rigid assembly. Express the original
        // camera extrinsics in the updated sensor frame with one common change;
        // per-camera setters would invalidate unchanged image-space FOV masks.
        const auto T_new_old=T_SB*blockPose(rig->second)*source->T_SC(0)->inverse();
        result->transformCameraSystemReferenceFrame(T_new_old);
    }
    synchronizeFrame(id,*result);
    return result;
}
void SlidingWindowManager::synchronizeFrame(StateId id,MultiFrame& target) const {
    const auto source=frames_.measurements(id);
    if(!source || target.id()!=id.value() || target.timestamp()!=source->timestamp()
        || target.numFrames()!=source->numFrames()) throw std::invalid_argument("association target frame identity differs");
    for(size_t c=0;c<target.numFrames();++c)
        if(target.numKeypoints(c)!=source->numKeypoints(c) || target.geometry(c).get()!=source->geometry(c).get())
            throw std::invalid_argument("association target feature layout differs");
    for(size_t c=0;c<target.numFrames();++c) for(size_t k=0;k<target.numKeypoints(c);++k) {
        target.setLandmarkId(c,k,0); target.setLandmark(c,k,Eigen::Vector4d::Zero(),false);
    }
    std::map<LandmarkId,MapPoint2> exportedPoints;
    for(const auto& key:landmarks_.inFrame(id)) {
        const auto observation=landmarks_.find(key); if(!observation) continue;
        auto cached=exportedPoints.find(observation->landmark);
        if(cached==exportedPoints.end()) {
            // Frame export needs coordinates/identity, not a copy of every other
            // observation of this point. Keep the full getLandmark() API unchanged.
            const auto metadata=landmarks_.find(observation->landmark); if(!metadata) continue;
            MapPoint2 point{}; point.id=metadata->id; point.point.setZero();
            point.isInitialised=metadata->initialized;
            if(metadata->initialized) {
                Eigen::Vector3d world; std::string error;
                if(!pointWorld(graph_,landmarks_,metadata->id,world,error)) continue;
                point.point.head<3>()=world; point.point[3]=1;
            }
            cached=exportedPoints.emplace(observation->landmark,std::move(point)).first;
        }
        const auto& point=cached->second;
        target.setLandmarkId(key.cameraIndex,key.keypointIndex,point.id.value());
        target.setLandmark(key.cameraIndex,key.keypointIndex,point.point,point.isInitialised);
    }
}
// 同时校验图与测量仓库之间的契约：帧/观测存在性、路标锚、rho 与 initialized 状态、
// 活因子绑定及 absorbed 证据保护。仅检查 Ceres 参数维度不足以保证窗口生命周期一致。
bool SlidingWindowManager::validBinding(const WindowObservation& observation,const WindowLandmark& point,
    std::string& error) const {
    auto factor=graph_.factors.find(observation.factorId);
    unsigned dependencies=0;
    if(factor!=graph_.factors.end()) for(auto key:factor->second.keys) {
        if(key==BlockKey::pose(StateId(point.anchor.frameId))) dependencies|=1;
        if(key==BlockKey::pose(StateId(observation.key.frameId))) dependencies|=2;
        if(key==BlockKey{BlockKind::CameraExtrinsic,0}) dependencies|=4;
        if(key==BlockKey{BlockKind::Landmark,observation.landmark.value()}) dependencies|=8;
    }
    if(factor==graph_.factors.end() || factor->second.kind!=FactorKind::Visual
        || factor->second.cost->num_residuals()!=2
        || factor->second.sensorEpoch.value()!=observation.key.frameId
        || (factor->second.lifecycle!=FactorLifecycle::Active && factor->second.lifecycle!=FactorLifecycle::Pending)
        || dependencies!=15) {
        error="observation/factor binding mismatch"; return false;
    }
    return true;
}

// The input gate checked all bindings. Marginalizer::compute checked every
// factor again after chart preparation, and selected all incident active
// factors. After that point this path only erases rows and demotes tracks.
// Verify the new prior, the outgoing cut, and the closure of edited tracks.
bool SlidingWindowManager::validateEviction(const WindowJournal& log,MarginalizationReport& report) const {
    auto& error=report.message;
    const auto victim=report.removed;
    const auto fail=[&](const char* text) { error=text; return false; };
    if(!graph_.validFrom(log.firstNew,&error)) return false;
    if(order_.size()!=frames_.epochs_.size() || order_.size()!=frames_.records_.size() ||
       frames_.find(victim) || frames_.epochs_.count(victim) || landmarks_.byFrame_.count(victim) ||
       graph_.blocks.count(BlockKey::pose(victim)) || graph_.blocks.count(BlockKey::speedBias(victim)))
        return fail("evicted frame still has live dependencies");
    auto tomb=landmarks_.absorbedKeys_.lower_bound(KeypointIdentifier(victim.value(),0,0));
    if(tomb!=landmarks_.absorbedKeys_.end() && tomb->frameId==victim.value())
        return fail("evicted frame has a consumed view");
    for(const auto& item:graph_.blocks) if(item.second.owner==victim)
        return fail("evicted owner retained a parameter");
    for(const auto& node:log.factors) if(node.mapped().kind==FactorKind::Visual &&
        landmarks_.byFactor_.count(node.key())) return fail("erased visual factor remains indexed");
    for(const auto& node:log.bindings) if(landmarks_.byFactor_.count(node.key()))
        return fail("stale reverse observation binding");

    std::vector<LandmarkId> dirty;
    dirty.reserve(log.removed.size()+log.tracks.size()+log.views.size());
    for(const auto& edit:log.tracks) dirty.push_back(edit.id);
    for(const auto& edit:log.views) dirty.push_back(edit.landmark);
    for(const auto& node:log.removed) {
        const auto& key=node.key();
        const auto& v=node.mapped();
        dirty.push_back(v.landmark);
        const auto& frame=landmarks_.inFrame(StateId(key.frameId));
        const auto& track=landmarks_.ofLandmark(v.landmark);
        if(landmarks_.find(key) || std::binary_search(frame.begin(),frame.end(),key) ||
           std::binary_search(track.begin(),track.end(),key)) return fail("erased view remains indexed");
    }
    std::sort(dirty.begin(),dirty.end());
    dirty.erase(std::unique(dirty.begin(),dirty.end()),dirty.end());
    report.checkedTracks=dirty.size();
    for(auto id:dirty) {
        const auto* point=landmarks_.find(id);
        const auto& keys=landmarks_.ofLandmark(id);
        const auto rho=graph_.blocks.find({BlockKind::Landmark,id.value()});
        if(!point) {
            if(!keys.empty() || rho!=graph_.blocks.end()) return fail("retired landmark retains state");
            continue;
        }
        const auto* anchor=landmarks_.find(point->anchor);
        if(!anchor || anchor->landmark!=id || !frames_.contains(point->anchor) ||
           !point->anchorBearing.allFinite() || std::abs(point->anchorBearing.norm()-1)>1e-6 ||
           point->initialized!=(rho!=graph_.blocks.end()) || keys.empty())
            return fail("invalid changed landmark anchor");
        if(point->initialized) {
            const auto& p=rho->second;
            if(!p.owner || p.owner->value()!=point->anchor.frameId || p.value.size()!=1 || p.manifold ||
                p.value[0]<options_.minInverseDepth || p.value[0]>options_.maxInverseDepth)
                return fail("invalid changed range");
        }
        // Deletions preserve the ordering and uniqueness certified at input.
        for(const auto& key:keys) {
            const auto* view=landmarks_.find(key);
            const auto& frame=landmarks_.inFrame(StateId(key.frameId));
            if(!view || view->landmark!=id || !std::binary_search(frame.begin(),frame.end(),key) ||
               !frames_.contains(key)) return fail("changed view lost an index");
            if(view->use==ObservationUse::LiveFactor) {
                auto binding=landmarks_.byFactor_.find(view->factorId);
                if(binding==landmarks_.byFactor_.end() || !(binding->second==key) || landmarks_.consumed(key))
                    return fail("invalid changed live view");
                if(!validBinding(*view,*point,error)) return false;
            } else if((view->use==ObservationUse::Absorbed && !landmarks_.consumed(key)) ||
                      (view->use==ObservationUse::TrackingOnly && view->factorId))
                return fail("invalid changed view lifecycle");
        }
    }
    return true;
}

bool SlidingWindowManager::valid(std::string& error) const {
    // Validate the two independent indexes concurrently before following
    // any links between them. Keep the same error precedence as serial
    // validation, and leave small windows on the calling thread.
    std::string indexError;
    std::optional<ComputeBudget> quota;
    JoinedTask<bool> checked;
    if(options_.numThreads>=3 && graph_.factors.size()>=512 && landmarks_.size()>=128) {
        try {
            quota.emplace(2);
            if(quota->threads()>1) checked=numericWorkers().submit([this,&indexError]{return landmarks_.valid(indexError);});
        } catch(const std::system_error&) {}
    }
    if(!graph_.valid(&error)) return false;
    if(checked.valid()) {
        if(!checked.get()) { error=std::move(indexError); return false; }
    } else if(!landmarks_.valid(error)) return false;
    if(order_.size()!=frames_.epochs_.size() || order_.size()!=frames_.records_.size()) {
        error="window frame cardinality mismatch"; return false;
    }
    for(auto id:order_) if(!frames_.epochs_.count(id) || !frames_.find(id)
        || !graph_.blocks.count(BlockKey::pose(id)) || !graph_.blocks.count(BlockKey::speedBias(id))) {
        error="frame metadata/state blocks disagree"; return false;
    }
    for(const auto& item:graph_.blocks) {
        if(item.first.isState() && !frames_.epochs_.count(StateId(item.first.id))) { error="state block has no frame"; return false; }
        if(item.first.kind==BlockKind::Landmark) {
            auto record=landmarks_.find(LandmarkId(item.first.id));
            if(!record || !record->initialized || !item.second.owner || item.second.owner->value()!=record->anchor.frameId
                || item.second.value.size()!=1 || item.second.manifold || item.second.value[0]<options_.minInverseDepth || item.second.value[0]>options_.maxInverseDepth) {
                error="landmark metadata/rho/anchor owner mismatch"; return false;
            }
        }
    }
    for(const auto& item:landmarks_.landmarks_) {
        const auto& point=item.second; const auto anchor=landmarks_.find(point.anchor);
        if(!anchor || anchor->landmark!=point.id || !frames_.contains(point.anchor)
            || !point.anchorBearing.allFinite() || std::abs(point.anchorBearing.norm()-1.0)>1e-6
            || point.initialized!=(graph_.blocks.count({BlockKind::Landmark,point.id.value()})!=0)) {
            error="landmark anchor/parameter is missing"; return false;
        }
    }
    // Observation keys are ordered by frame. Resolve the immutable feature layout
    // once per frame instead of repeating record/epoch tree lookups for every ray.
    uint64_t checkedFrame=0;
    const MultiFrame* checkedMeasurements=nullptr;
    for(const auto& item:landmarks_.observations_) {
        const auto& observation=item.second;
        if(item.first.frameId!=checkedFrame) {
            checkedFrame=item.first.frameId;
            const auto record=frames_.find(StateId(checkedFrame));
            checkedMeasurements=record?record->measurements.get():nullptr;
        }
        if(!checkedMeasurements || item.first.cameraIndex>=checkedMeasurements->numFrames()
            || item.first.keypointIndex>=checkedMeasurements->numKeypoints(item.first.cameraIndex)) {
            error="observation key is outside attached frame"; return false;
        }
        if(observation.use==ObservationUse::LiveFactor) {
            if(!validBinding(observation,landmarks_.landmarks_.at(observation.landmark),error)) return false;
        }
    }
    // Factor IDs have the same order in both indexes, including gaps
    // left by rejected measurements. Preserve the orphan check in one pass.
    auto binding=landmarks_.byFactor_.begin();
    for(const auto& item:graph_.factors) if(item.second.kind==FactorKind::Visual
        && (item.second.lifecycle==FactorLifecycle::Active || item.second.lifecycle==FactorLifecycle::Pending)) {
        while(binding!=landmarks_.byFactor_.end() && binding->first<item.first) ++binding;
        if(binding!=landmarks_.byFactor_.end() && binding->first==item.first) continue;
        for(auto key:item.second.keys) if(key.kind==BlockKind::Landmark) {
            error="visual landmark factor has no managed observation"; return false;
        }
    }
    for(const auto& key:landmarks_.absorbedKeys_) if(!frames_.epochs_.count(StateId(key.frameId))) {
        error="consumed-observation tombstone outlived its frame"; return false;
    }
    return true;
}
} }
