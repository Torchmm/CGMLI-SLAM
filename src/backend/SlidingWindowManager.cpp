/*
 * 中文阅读导引：SlidingWindowManager.cpp
 * 固定窗口的拓扑与所有权管理器：维护 epoch 顺序、参数块、活动/待激活因子、帧和路标仓库。
 * OLD 与 SECOND_NEW 决定退出状态，IMU 桥接、路标处理和 Schur 先验共同保持存活状态约束。
 * 退出流程在候选图和候选测量仓库上完成，只有完整验证成功才替换原窗；逻辑键与 owner 决定级联删除范围。
 */
#include "SlidingWindowManager.hpp"
#include "WindowVisualFactor.hpp"
#include "WindowJournal.hpp"
#include <factor/BodyImuFactor.hpp>
#include <visual/MultiFrame.hpp>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <stdexcept>

namespace cgmli {
    namespace backend {
        SlidingWindowManager::SlidingWindowManager(const BackendOptions& o) : options_(o), marginalizer_(o) { options_.validate(); }
        SlidingWindowManager::SlidingWindowManager(const SlidingWindowManager& source,BackendGraph&& graph,LandmarkStore&& landmarks,FrameStore&& frames)
            :options_(source.options_),marginalizer_(source.marginalizer_),graph_(std::move(graph)),order_(source.order_),
             frames_(std::move(frames)),landmarks_(std::move(landmarks)),history_(source.history_),largestEpochId_(source.largestEpochId_),
             largestTimestampNs_(source.largestTimestampNs_),nextFactorId_(source.nextFactorId_),deferPendingActivation_(source.deferPendingActivation_) {}
        void SlidingWindowManager::recordEvent(FactorEvent event) {
            history_.push_back(std::move(event));
            while(history_.size()>options_.historySize) history_.pop_front();
        }
        void SlidingWindowManager::record(const FactorRecord& f) {
            // Do not retain cost objects or sensor payloads in history. Its bounded event
            // queue is diagnostic only and is never replayed as optimization evidence.
            recordEvent({f.id,f.kind,f.lifecycle,f.reason});
        }
        void SlidingWindowManager::collectTerminalFactors(std::vector<KeypointIdentifier>* rejectedVisual,WindowJournal* log) {
            for (auto it = graph_.factors.begin(); it != graph_.factors.end();) {
                if (it->second.lifecycle == FactorLifecycle::Rejected || it->second.lifecycle == FactorLifecycle::Marginalized) {
                    if(rejectedVisual && it->second.lifecycle==FactorLifecycle::Rejected) {
                        const auto observation=landmarks_.byFactor_.find(it->first);
                        if(observation!=landmarks_.byFactor_.end()) rejectedVisual->push_back(observation->second);
                    }
                    landmarks_.factorRemoved(it->first,it->second.lifecycle==FactorLifecycle::Marginalized,log);
                    record(it->second); it = WindowJournal::erase(graph_.factors,it,log);
                }
                else ++it;
            }
            if(rejectedVisual) std::sort(rejectedVisual->begin(),rejectedVisual->end());
        }
        bool SlidingWindowManager::ready(const FactorRecord& f) const {
            // Both epoch metadata and parameter buffers must exist. Checking only keys
            // would miss explicit observation/anchor dependencies carried by the factor.
            for (auto id : f.epochs) if (!frames_.epochs_.count(id)) return false;
            for (auto key : f.keys) if (!graph_.blocks.count(key)) return false;
            return true;
        }
        bool SlidingWindowManager::healthy(const FactorRecord& f) const {
            // sensorEpoch identifies the observer/measurement epoch, not necessarily an
            // inverse-depth anchor. Degraded measurements remain eligible for optimization;
            // the facade independently applies the stricter calibration-unlock policy.
            if (f.kind != FactorKind::Visual && f.kind != FactorKind::Lidar) return true;
            auto e = frames_.epochs_.find(f.sensorEpoch);
            if (e == frames_.epochs_.end()) return false;
            return (f.kind == FactorKind::Visual ? e->second.visual : e->second.lidar) != SensorHealth::Invalid;
        }
        void SlidingWindowManager::activatePending() {
            // A cost may arrive before its future state or landmark. Once dependencies
            // exist, validate their actual dimensions before passing pointers to Ceres.
            for (auto& item : graph_.factors) {
                auto& f = item.second;
                if (f.lifecycle != FactorLifecycle::Pending || !ready(f)) continue;
                bool sizes = true;
                std::set<StateId> deps(f.epochs.begin(), f.epochs.end());
                for (size_t i = 0; i < f.keys.size(); ++i) {
                    sizes = sizes && graph_.blocks.at(f.keys[i]).value.size() == f.cost->parameter_block_sizes()[i];
                    const auto& p = graph_.blocks.at(f.keys[i]);
                    if (p.owner) deps.insert(*p.owner);
                }
                f.epochs.assign(deps.begin(), deps.end());
                if (!sizes || !healthy(f)) {
                    f.lifecycle = FactorLifecycle::Rejected; f.reason = sizes ? "sensor invalid" : "pending parameter size mismatch";
                }
                else {
                    if(f.imuReplay) factor::configureBodyImuDuration(f,options_.maxImuIntervalSeconds,
                        *estimate(StateId(f.keys[0].id)),*estimate(StateId(f.keys[2].id)));
                    f.lifecycle = FactorLifecycle::Active; record(f);
                }
            }
            collectTerminalFactors();
        }
        bool SlidingWindowManager::append(const StateEstimate& s, std::string& error) {
            // Never reuse an evicted slot's ID or reinterpret its timestamp after a td update.
            // The one extra slot is needed to optimize the new state before choosing a victim.
            if (!s.id.isInitialised() || s.id.value() <= largestEpochId_ || (largestEpochId_ && s.timestamp.toNSec() <= largestTimestampNs_)) {
                error = "FusionEpoch IDs and physical timestamps must strictly increase"; return false;
            }
            if (size() >= options_.windowSize + 1) { error = "window insertion slot occupied; solve/marginalize before appending"; return false; }
            auto p = ParameterBlock::pose(BlockKey::pose(s.id), s.T_WB, s.id);
            auto v = ParameterBlock::euclidean(BlockKey::speedBias(s.id), s.speedBias, s.id);
            if (!p.valid(&error) || !v.valid(&error)) return false;
            graph_.blocks.emplace(p.key, std::move(p)); graph_.blocks.emplace(v.key, std::move(v));
            // Sensor arrival is independent: a state can be IMU-only, but cannot become a
            // normal visual/LiDAR keyframe while both exteroceptive modalities are invalid.
            const bool keyframe = s.keyframe && (s.visual != SensorHealth::Invalid || s.lidar != SensorHealth::Invalid);
            frames_.insert(EpochNode{ s.id,s.timestamp,s.visual,s.lidar,keyframe }); order_.push_back(s.id);
            const auto td=graph_.blocks.find({BlockKind::CameraTimeOffset,0});
            frames_.records_.at(s.id).referenceCameraTimeOffset=td==graph_.blocks.end()?0.0:td->second.value[0];
            largestEpochId_ = s.id.value(); largestTimestampNs_ = s.timestamp.toNSec();
            activatePending(); return true;
        }
        bool SlidingWindowManager::addParameter(ParameterBlock p, std::string& error) {
            if(p.key.kind==BlockKind::Landmark) { error="use addLandmark/initializeLandmark to keep geometry and graph consistent"; return false; }
            if (!p.valid(&error)) return false;
            if (p.key.isState() || graph_.blocks.count(p.key)) { error = "state insertion/replacing existing parameter is forbidden"; return false; }
            if (p.owner && !frames_.epochs_.count(*p.owner)) { error = "local parameter owner is outside active window"; return false; }
            if (p.key.kind == BlockKind::Landmark && !p.owner) { error = "landmark must declare its anchor owner"; return false; }
            graph_.blocks.emplace(p.key, std::move(p)); activatePending(); return true;
        }
        bool SlidingWindowManager::configureParameter(BlockKey k, bool constant, const Eigen::VectorXd& lower,
            const Eigen::VectorXd& upper, std::string& error) {
            // Validate a copy first so invalid bounds cannot partially alter a live block.
            auto p = graph_.blocks.find(k);
            if (p == graph_.blocks.end()) { error = "parameter not found"; return false; }
            auto candidate = p->second; candidate.constant = constant; candidate.lower = lower; candidate.upper = upper;
            if (!candidate.valid(&error)) return false;
            p->second = std::move(candidate); return true;
        }
        FactorSubmission SlidingWindowManager::addFactor(FactorRecord f) { return submitFactor(std::move(f)); }
        FactorSubmission SlidingWindowManager::submitFactor(FactorRecord f,bool managedObservation) {
            // Even rejected submissions consume an ID, keeping event logs unambiguous.
            FactorSubmission out;
            if (!nextFactorId_) throw std::overflow_error("factor ID exhausted");
            f.id = nextFactorId_++; out.id = f.id;
            const auto reject = [&](const char* text) {
                f.lifecycle = FactorLifecycle::Rejected; f.reason = text; record(f); out.message = text; return out;
                };
            if(f.kind==FactorKind::Visual && !managedObservation) for(auto key:f.keys)
                if(key.kind==BlockKind::Landmark) return reject("use addObservation for visual landmark factors");
            for(auto key:f.keys) if(key.kind==BlockKind::Landmark) {
                const auto point=landmarks_.find(LandmarkId(key.id));
                if(!point || !point->initialized) return reject("landmark factor requires a managed initialized point");
            }
            if (!f.cost || f.cost->num_residuals() <= 0 || f.keys.empty()
                || f.keys.size() != f.cost->parameter_block_sizes().size() || !(f.nisThreshold > 0)
                || f.kind == FactorKind::Marginalization) return reject("invalid factor contract");
            if(f.imuReplay && (f.kind!=FactorKind::Imu || f.keys.size()!=(f.imuReplay->parameters && f.imuReplay->parameters->estimate_gravity_direction?5u:4u) || f.cost->num_residuals()!=15
                || f.keys[0].kind!=BlockKind::Pose || f.keys[1].kind!=BlockKind::SpeedBias
                || f.keys[2].kind!=BlockKind::Pose || f.keys[3].kind!=BlockKind::SpeedBias
                || f.keys[0].id!=f.keys[1].id || f.keys[2].id!=f.keys[3].id
                || !f.imuReplay->parameters || f.imuReplay->samples.size()<2
                || (f.imuReplay->parameters->estimate_gravity_direction && f.keys.back()!=BlockKey::gravityDirection())
                || f.imuReplay->end<=f.imuReplay->start))
                return reject("invalid native IMU layout");
            if(!f.solveEnabled && !f.imuReplay) return reject("only native IMU intervals may be suppressed");
            std::set<BlockKey> unique;
            // Infer state and anchor dependencies from keys/owners in addition to the
            // caller's declared epochs. This prevents a local variable outliving its anchor.
            std::set<StateId> deps(f.epochs.begin(), f.epochs.end());
            for (size_t i = 0; i < f.keys.size(); ++i) {
                auto k = f.keys[i];
                // One Ceres residual cannot list the same parameter block twice. Same-epoch
                // cross-camera factors must combine those derivatives in their factory.
                if (!unique.insert(k).second) return reject("duplicate parameter block in one factor");
                if (k.isState()) deps.insert(StateId(k.id));
                auto p = graph_.blocks.find(k);
                if (p != graph_.blocks.end()) {
                    if (p->second.owner) deps.insert(*p->second.owner);
                    if (p->second.value.size() != f.cost->parameter_block_sizes()[i]) return reject("factor size mismatch");
                }
            }
            if (f.kind == FactorKind::Visual || f.kind == FactorKind::Lidar) {
                if (!f.sensorEpoch.isInitialised()) return reject("sensor factor requires sensorEpoch");
                deps.insert(f.sensorEpoch);
            }
            for (auto id : deps) {
                // An absent ID beyond the high-water mark can still arrive; an absent
                // past ID cannot. Marginalization priors are never reopened for late data.
                if (!id.isInitialised()) return reject("zero epoch dependency");
                if (!frames_.epochs_.count(id) && id.value() <= largestEpochId_) return reject("late factor targets an evicted/skipped epoch");
                // An epoch dependency must actually occur in the factor graph, not be baked as a fixed pose.
                bool connected = false;
                for (auto k : f.keys) {
                    auto p = graph_.blocks.find(k);
                    connected = connected || (k.isState() && k.id == id.value())
                        || (p != graph_.blocks.end() && p->second.owner && *p->second.owner == id);
                }
                if (!connected) return reject("epoch dependency has no connected parameter");
            }
            f.epochs.assign(deps.begin(), deps.end());
            const bool active = ready(f);
            if (active && !healthy(f)) return reject("sensor invalid");
            if (!active) {
                // Bound storage even when a producer repeatedly references dependencies
                // that never arrive. Pending costs do not contribute to the current solve.
                size_t pending = 0;
                for (const auto& item : graph_.factors) if (item.second.lifecycle == FactorLifecycle::Pending) ++pending;
                if (pending >= options_.maxPendingFactors) return reject("pending factor budget exceeded");
            }
            f.lifecycle = active ? FactorLifecycle::Active : FactorLifecycle::Pending;
            if(active && f.imuReplay) factor::configureBodyImuDuration(f,options_.maxImuIntervalSeconds,
                *estimate(StateId(f.keys[0].id)),*estimate(StateId(f.keys[2].id)));
            out.lifecycle = f.lifecycle; record(f); graph_.factors.emplace(f.id, std::move(f)); return out;
        }
        bool SlidingWindowManager::rejectFactor(FactorId id, const std::string& reason) {
            auto f = graph_.factors.find(id); if (f == graph_.factors.end()) return false;
            f->second.lifecycle = FactorLifecycle::Rejected; f->second.reason = reason; collectTerminalFactors(); return true;
        }
        bool SlidingWindowManager::setHealth(StateId id, SensorHealth v, SensorHealth l) {
            auto e = frames_.epochs_.find(id); if (e == frames_.epochs_.end()) return false;
            const bool invalidated=(v==SensorHealth::Invalid && e->second.visual!=SensorHealth::Invalid)
                || (l==SensorHealth::Invalid && e->second.lidar!=SensorHealth::Invalid);
            e->second.visual = v; e->second.lidar = l;
            if (v == SensorHealth::Invalid && l == SensorHealth::Invalid) (void)setKeyframe(id,false);
            // Valid/degraded updates cannot invalidate a live measurement. In
            // particular the unused LiDAR remaining Invalid needs no graph scan.
            if(invalidated) for (auto& item : graph_.factors) {
                auto& f = item.second;
                if (f.sensorEpoch == id && !healthy(f) && f.lifecycle == FactorLifecycle::Active) {
                    f.lifecycle = FactorLifecycle::Rejected; f.reason = "sensor became invalid";
                }
            }
            // Health alone never supplies a missing epoch or parameter.
            // Pending activation runs at insertion and at batch completion.
            if(invalidated && !deferPendingActivation_) collectTerminalFactors();
            return true;
        }
        bool SlidingWindowManager::setKeyframe(StateId id, bool keyframe) {
            auto e = frames_.epochs_.find(id); if (e == frames_.epochs_.end()) return false;
            if (keyframe && e->second.visual == SensorHealth::Invalid && e->second.lidar == SensorHealth::Invalid) return false;
            if(options_.vinsLandmarkMigration && e->second.keyframe && !keyframe)
                for(const auto& item:landmarks_.landmarks_)
                    if(item.second.initialized && item.second.anchor.frameId==id.value())return false;
            e->second.keyframe = keyframe; return true;
        }
        namespace {
        // Share one eligibility check between the eviction preview and the private
        // commit graph. A prior on the middle velocity/bias or another state
        // constraint requires Schur bridging, even when raw IMU samples exist.
        struct ImuBridge {
            FactorId incoming=0, outgoing=0;
            size_t count=0;
            bool external=false;
            bool canReplay() const { return count==2 && incoming && outgoing && !external; }
        };
        ImuBridge inspectImuBridge(const BackendGraph& graph,StateId left,StateId middle,StateId right) {
            ImuBridge bridge;
            const auto pose=BlockKey::pose(middle),speed=BlockKey::speedBias(middle);
            if(graph.prior) {
                const auto& keys=graph.prior->keys();
                bridge.external=std::find(keys.begin(),keys.end(),speed)!=keys.end();
            }
            for(const auto& item:graph.factors) {
                const auto& f=item.second;
                if(f.lifecycle!=FactorLifecycle::Active || f.kind==FactorKind::Visual) continue;
                if(f.kind!=FactorKind::Imu) {
                    if(std::any_of(f.keys.begin(),f.keys.end(),[&](auto key){return key==pose || key==speed;}))
                        bridge.external=true;
                    continue;
                }
                if(std::find(f.keys.begin(),f.keys.end(),pose)==f.keys.end()) continue;
                ++bridge.count;
                if(!f.imuReplay) continue;
                if(f.keys[0]==BlockKey::pose(left) && f.keys[2]==pose) bridge.incoming=item.first;
                if(f.keys[0]==pose && f.keys[2]==BlockKey::pose(right)) bridge.outgoing=item.first;
            }
            return bridge;
        }
        }
        MarginalizationPolicy SlidingWindowManager::choosePolicy() const {
            // The frontend decides whether the penultimate epoch deserves long-term
            // retention. A non-keyframe is removed while the newest prediction survives.
            if (size() < 2 || frames_.epochs_.at(order_[size() - 2]).keyframe) return MarginalizationPolicy::MARGIN_OLD;
            // During long visual outages repeated SECOND_NEW would eventually
            // replace two short edges with a storage-only interval. Keep the
            // intermediate state instead. Explicit eviction requests bypass this.
            if(size()>=3) {
                const auto left=order_[size()-3],middle=order_[size()-2],right=order_.back();
                if((frames_.epochs_.at(right).timestamp-frames_.epochs_.at(left).timestamp).toSec()>options_.maxImuIntervalSeconds
                    && inspectImuBridge(graph_,left,middle,right).canReplay())
                    return MarginalizationPolicy::MARGIN_OLD;
            }
            return MarginalizationPolicy::MARGIN_SECOND_NEW;
        }
        bool SlidingWindowManager::canOptimizeLatestTwo() const {
            if(!needsMarginalization() || size()<3 || choosePolicy()!=MarginalizationPolicy::MARGIN_SECOND_NEW) return false;
            const auto left=order_[size()-3],middle=order_[size()-2],right=order_.back();
            const auto& latest=frames_.epochs_.at(right);
            if(latest.keyframe || latest.visual!=SensorHealth::Valid || latest.lidar!=SensorHealth::Invalid) return false;
            const auto& leftEpoch=frames_.epochs_.at(left);
            const auto& middleEpoch=frames_.epochs_.at(middle);
            if((latest.timestamp-leftEpoch.timestamp).toSec()>options_.maxImuIntervalSeconds) return false;
            const auto middlePose=BlockKey::pose(middle),middleSpeed=BlockKey::speedBias(middle);
            if(graph_.prior && std::find(graph_.prior->keys().begin(),graph_.prior->keys().end(),middleSpeed)
                !=graph_.prior->keys().end()) return false;
            const auto interval=[](const FactorRecord& factor,const EpochNode& from,const EpochNode& to) {
                return factor.solveEnabled && factor.imuReplay && factor.imuReplay->completeSamples
                    && factor.imuReplay->start==from.timestamp && factor.imuReplay->end==to.timestamp
                    && factor.imuReplay->parameters
                    && factor.keys.size()==(factor.imuReplay->parameters->estimate_gravity_direction?5u:4u)
                    && factor.keys.front()==BlockKey::pose(from.id)
                    && factor.keys[2]==BlockKey::pose(to.id);
            };
            bool incoming=false,outgoing=false;
            size_t imuEdges=0;
            for(const auto& item:graph_.factors) {
                const auto& f=item.second;
                if(f.lifecycle!=FactorLifecycle::Active || f.kind==FactorKind::Visual) continue;
                if(std::none_of(f.keys.begin(),f.keys.end(),[&](BlockKey k) {return k==middlePose || k==middleSpeed;}))
                    continue;
                if(f.kind!=FactorKind::Imu) return false;
                ++imuEdges;
                incoming=incoming || interval(f,leftEpoch,middleEpoch);
                outgoing=outgoing || interval(f,middleEpoch,latest);
            }
            return imuEdges==2 && incoming && outgoing;
        }
        std::optional<StateEstimate> SlidingWindowManager::estimate(StateId id) const {
            auto e = frames_.epochs_.find(id); if (e == frames_.epochs_.end()) return std::nullopt;
            StateEstimate s;
            s.id = id; s.timestamp = e->second.timestamp; s.visual = e->second.visual; s.lidar = e->second.lidar; s.keyframe = e->second.keyframe;
            s.T_WB = blockPose(graph_.blocks.at(BlockKey::pose(id)));
            s.speedBias = graph_.blocks.at(BlockKey::speedBias(id)).value;
            const auto gravity=graph_.blocks.find(BlockKey::gravityDirection());
            if(gravity!=graph_.blocks.end()) s.gravityDirection=gravity->second.value;
            return s;
        }
        // 退出前预处理同时管理 IMU 桥接和路标坐标重置；当前 FEJ 先验及其引用数值受保护。
        // 这里仅改候选图，稍后 Schur 才把要退出的变量与关联历史信息真正消元。
        bool SlidingWindowManager::prepareEviction(MarginalizationReport& out,BackendGraph& graph,
            LandmarkStore& store,FrameStore& frames,std::vector<FactorEvent>& discarded,
            std::map<LandmarkId,std::string>& reasons,std::string& error,WindowJournal* log) {
            const bool redundant=out.policy==MarginalizationPolicy::MARGIN_SECOND_NEW;
            // Chart resets may replace ONLY live measurement costs. Freeze every
            // block used by the incoming FEJ prior until the later Schur step.
            const auto incomingPrior=graph.prior;
            std::vector<Eigen::VectorXd> protectedValues;
            if(incomingPrior) for(auto key:incomingPrior->keys()) protectedValues.push_back(graph.blocks.at(key).value);
            out.resetPriorProtectedBlocks=protectedValues.size();
            std::set<BlockKey> priorKeys;
            if(graph.prior) priorKeys.insert(graph.prior->keys().begin(),graph.prior->keys().end());
            // SECOND_NEW 是倒数第二帧冗余退出。只有可重放的两段 IMU、无未知外部状态约束、
            // 且待退 speedBias 尚未在旧先验中时，才可用拼接原始样本的新边替代两条旧边；否则保持 Schur 桥接。
            if(redundant && order_.size()>=3) {
                const auto left=order_[order_.size()-3],right=order_.back();
                const auto bridge=inspectImuBridge(graph,left,out.removed,right);
                // A native second-newest SB must not already carry an absorbed IMU
                // bridge. Mixing that bridge with replay would double-count samples.
                // External/non-replayable factors retain the exact Schur fallback.
                out.imuMode=bridge.count?"prior_bridge":"none";
                if(bridge.canReplay()) {
                    const auto a=bridge.incoming,b=bridge.outgoing;
                    const auto& first=graph.factors.at(a); const auto& second=graph.factors.at(b);
                    FactorRecord merged;
                    if(!factor::mergeBodyImuRecords(first,second,*estimate(left),*estimate(right),
                        options_.maxImuSamplesPerEpoch,merged,error,options_.maxImuIntervalSeconds,options_.incrementalImu)) return false;
                    if(!nextFactorId_) { error="IMU merge factor ID exhausted"; return false; }
                    merged.id=nextFactorId_++; merged.lifecycle=FactorLifecycle::Active;
                    frames.records_.at(right).imuSamples=std::make_shared<const ImuMeasurementDeque>(merged.imuReplay->samples);
                    discarded.push_back({a,FactorKind::Imu,FactorLifecycle::Rejected,"replaced by concatenated IMU interval"});
                    discarded.push_back({b,FactorKind::Imu,FactorLifecycle::Rejected,"replaced by concatenated IMU interval"});
                    WindowJournal::erase(graph.factors,a,log); WindowJournal::erase(graph.factors,b,log);
                    const bool enabled=merged.solveEnabled;
                    const bool appended=merged.imuReplay->integrationMode=="incremental";
                    if(enabled) { if(appended) ++out.incrementalImuMerges; else ++out.fullImuMerges; }
                    graph.factors.emplacePinned(merged.id,std::move(merged));
                    out.replacedImuFactors=2; out.imuMode=!enabled?"suppressed_duration":appended?"incremental":"reintegrated";
                }
            }
            // 建立不能随意更换深度坐标的路标集合：未知来源因子或非活动依赖可能隐含旧 rho 的约束。
            // 随后逐个处理以退出帧为锚的路标，种子可换参考，成熟点需按策略审计/消元/迁移。
            std::set<LandmarkId> externalLandmarks;
            // Information-preserving OLD and VINS never reset a mature chart
            // here. Otherwise merge the two ordered id indexes in one pass.
            if(!options_.vinsLandmarkMigration && (redundant ||
                (!options_.preserveOldestVisualInformation && options_.resetOldestLandmarks && !options_.autoReanchorLandmarks))) {
                auto bound=store.byFactor_.begin();
                for(const auto& [id,f]:graph.factors) {
                    while(bound!=store.byFactor_.end() && bound->first<id) ++bound;
                    if(bound!=store.byFactor_.end() && bound->first==id && f.lifecycle==FactorLifecycle::Active) continue;
                    for(auto key:f.keys) if(key.kind==BlockKind::Landmark) externalLandmarks.insert(LandmarkId(key.id));
                }
            }
            for(auto& item:store.landmarks_) {
                auto& landmark=item.second;
                if(landmark.anchor.frameId!=out.removed.value()) continue;
                if(log) log->tracks.push_back(landmark);
                const BlockKey rho{BlockKind::Landmark,item.first.value()};
                const auto oldAnchor=store.find(landmark.anchor);
                std::vector<KeypointIdentifier> surviving;
                bool eligible=oldAnchor && oldAnchor->bearingVelocity.squaredNorm()==0;
                for(const auto& key:store.ofLandmark(item.first)) {
                    const auto& observation=*store.find(key);
                    eligible=eligible && observation.use!=ObservationUse::Absorbed && observation.bearingVelocity.squaredNorm()==0;
                    if(key.frameId!=out.removed.value()
                        && frames.epochs_.at(StateId(key.frameId)).visual!=SensorHealth::Invalid) surviving.push_back(key);
                }
                if(surviving.empty()) continue;
                const auto preferAnchor=[&](const auto& a,const auto& b) {
                    const bool ka=frames.epochs_.at(StateId(a.frameId)).keyframe,kb=frames.epochs_.at(StateId(b.frameId)).keyframe;
                    if(ka!=kb) return ka>kb;
                    if(a.frameId!=b.frameId) return a.frameId>b.frameId;
                    return a<b;
                };
                std::sort(surviving.begin(),surviving.end(),preferAnchor);
                if(!landmark.initialized) {
                    // Absorbed views may retain an appearance identity, never a
                    // new depth constraint. A future fresh view replaces this
                    // dormant seed anchor before depth can be initialized.
                    landmark.anchor=surviving.front(); landmark.anchorBearing=store.find(landmark.anchor)->bearing;
                    ++out.movedSeeds; continue;
                }
                // VINS-style mature depths are migrated only AFTER their old
                // visual costs/rho have been eliminated, never by editing a prior column.
                // 成熟点的 VINS 迁移在旧 rho 消去之后才执行，这里刻意跳过就地改锚。
                // 若直接改 owner/bearing 而保留旧先验中的 rho 列，会把不同坐标错误地当成同一个随机变量。
                if(options_.vinsLandmarkMigration) continue;
                if(!redundant && options_.preserveOldestVisualInformation) continue;
                if(priorKeys.count(rho)) { reasons[item.first]="historical_prior_coupled"; continue; }
                if(!eligible) { reasons[item.first]="absorbed_or_time_varying_anchor"; continue; }
                if(!redundant && (!options_.resetOldestLandmarks || options_.autoReanchorLandmarks)) continue;
                if(graph.blocks.at(rho).constant) { reasons[item.first]="constant_landmark_chart"; continue; }
                // This is a measurement-chart RESET after discarding an outgoing
                // anchor observation, not an invertible scalar reparameterization.
                // Never apply it to prior-coupled, moving-bearing or external costs.
                if(externalLandmarks.count(item.first)) { reasons[item.first]="external_or_pending_landmark_factor"; continue; }
                if(surviving.size()==1) {
                    MarginalizationReport::TrackTransition transition;
                    transition.id=item.first; transition.oldAnchor=landmark.anchor; transition.newAnchor=surviving.front();
                    transition.action="demote"; transition.reason="one_surviving_ray"; transition.survivingViews=1;
                    transition.previousTransitionFrame=landmark.lastTransitionFrame;
                    // A single retained ray cannot constrain range after the old
                    // anchor image is discarded. Keep the track as a seed rather
                    // than publishing an unconstrained finite point or retiring its
                    // ID. Future real multi-view support can initialize it again.
                    const auto keys=store.ofLandmark(item.first);
                    for(const auto& key:keys) {
                        auto& observation=store.observations_.at(key);
                        if(log) log->edit(observation);
                        if(observation.factorId) {
                            const auto id=observation.factorId; WindowJournal::erase(graph.factors,id,log); store.unbind(id,log);
                            discarded.push_back({id,FactorKind::Visual,FactorLifecycle::Rejected,"outgoing anchor lost multi-view range support"});
                            ++out.droppedVisualFactors;
                        }
                        observation.factorId=0; observation.use=ObservationUse::TrackingOnly;
                    }
                    graph.blocks.erase(rho); landmark.initialized=false;
                    landmark.anchor=surviving.front(); landmark.anchorBearing=store.find(landmark.anchor)->bearing;
                    ++landmark.demotionCount; landmark.lastTransitionFrame=order_.back().value();
                    transition.initializations=landmark.initializationCount; transition.resets=landmark.resetCount;
                    transition.demotions=landmark.demotionCount;
                    if(landmark.demotionCount>1) ++out.repeatedDemotions;
                    out.trackTransitions.push_back(std::move(transition));
                    out.demotedLandmarks.push_back(item.first); continue;
                }
                Eigen::Vector3d world;
                if(!pointWorld(graph,store,item.first,world,error)) return false;
                WindowLandmark replacement=landmark;
                std::optional<KeypointIdentifier> chosen; double newRho=0,maxRetainedNis=0;
                std::map<FactorId,FactorRecord> rebuilt;
                const double oldRho=graph.blocks.at(rho).value[0];
                bool hadGeometricCandidate=false;
                for(const auto& key:surviving) {
                    kinematics::Transformation camera;
                    if(!frames.cameraPose(graph,StateId(key.frameId),key.cameraIndex,camera,error)) return false;
                    const Eigen::Vector3d delta=camera.C().transpose()*(world-camera.r());
                    const auto& ray=store.find(key)->bearing;
                    const double range=delta.dot(ray);
                    if(range<=0 || !std::isfinite(range) || 1/range<options_.minInverseDepth
                        || std::atan2(delta.cross(ray).norm(),range)>options_.maxReanchorAngularError) continue;
                    const auto& coordinate=graph.blocks.at(rho);
                    if((coordinate.lower.size() && 1/range<coordinate.lower[0])
                        || (coordinate.upper.size() && 1/range>coordinate.upper[0])) continue;
                    hadGeometricCandidate=true;
                    replacement=landmark; replacement.anchor=key; replacement.anchorBearing=ray;
                    newRho=1/range; graph.blocks.at(rho).value[0]=newRho;
                    rebuilt.clear(); bool valid=true; maxRetainedNis=0;
                    for(const auto& retained:surviving) if(!(retained==key)) {
                        const auto& observation=*store.find(retained); FactorRecord f;
                        if(!observation.factorId || !makeWindowVisualFactor(replacement,*store.find(key),observation,frames,graph,options_,f,error)) {
                            valid=false; break;
                        }
                        const auto& previous=graph.factors.at(observation.factorId);
                        f.id=previous.id; f.lifecycle=previous.lifecycle; f.loss=previous.loss; f.nisThreshold=previous.nisThreshold;
                        std::vector<const double*> parameters;
                        for(auto k:f.keys) parameters.push_back(graph.blocks.at(k).value.data());
                        Eigen::Vector2d residual;
                        if(!f.cost->Evaluate(parameters.data(),residual.data(),nullptr) || !residual.allFinite()
                            || residual.squaredNorm()>f.nisThreshold) { valid=false; break; }
                        maxRetainedNis=std::max(maxRetainedNis,residual.squaredNorm());
                        rebuilt.emplace(f.id,std::move(f));
                    }
                    graph.blocks.at(rho).value[0]=oldRho;
                    // A newer ray can fail the existing NIS gate. Try another
                    // measured anchor before retiring an otherwise valid track.
                    if(valid) { chosen=key; break; }
                    error.clear();
                }
                graph.blocks.at(rho).value[0]=oldRho;
                if(!chosen) {
                    reasons[item.first]=hadGeometricCandidate?"reset_residual_gate_failed":"surviving_anchor_geometry_invalid";
                    error.clear(); continue;
                }
                MarginalizationReport::TrackTransition transition;
                transition.id=item.first; transition.oldAnchor=landmark.anchor; transition.newAnchor=*chosen;
                transition.action="reset"; transition.reason="anchor_evicted_prior_free";
                transition.previousTransitionFrame=landmark.lastTransitionFrame; transition.survivingViews=surviving.size();
                kinematics::Transformation newCamera;
                if(!frames.cameraPose(graph,StateId(chosen->frameId),chosen->cameraIndex,newCamera,error)) return false;
                transition.pointShift=(newCamera.C()*(replacement.anchorBearing/newRho)+newCamera.r()-world).norm();
                transition.maxRetainedNis=maxRetainedNis;
                ++replacement.resetCount; replacement.lastResetFrame=order_.back().value();
                replacement.lastTransitionFrame=order_.back().value();
                transition.initializations=replacement.initializationCount; transition.resets=replacement.resetCount;
                transition.demotions=replacement.demotionCount;
                if(replacement.resetCount>1) ++out.repeatedResets;
                out.trackTransitions.push_back(std::move(transition));
                const auto keys=store.ofLandmark(item.first);
                for(const auto& key:keys) {
                    auto& observation=store.observations_.at(key);
                    if(!observation.factorId) continue;
                    if(log) log->edit(observation);
                    if(rebuilt.count(observation.factorId)) {
                        auto& previous=graph.factors.at(observation.factorId);
                        if(log) log->replacements.push_back(std::move(previous));
                        previous=std::move(rebuilt.at(observation.factorId));
                    }
                    else {
                        const auto id=observation.factorId; WindowJournal::erase(graph.factors,id,log); store.unbind(id,log);
                        observation.factorId=0; observation.use=ObservationUse::TrackingOnly;
                        discarded.push_back({id,FactorKind::Visual,FactorLifecycle::Rejected,"outgoing anchor/chart observation removed"});
                        ++out.droppedVisualFactors;
                    }
                }
                landmark=replacement; graph.blocks.at(rho).owner=StateId(chosen->frameId); graph.blocks.at(rho).value[0]=newRho;
                out.resetLandmarks.push_back(item.first);
            }
            // Redundant frames (and the optional legacy OLD reset) discard their
            // image measurements. Information-preserving OLD leaves them intact
            // for joint elimination of the outgoing state and incident ranges.
            if(redundant || !options_.preserveOldestVisualInformation || options_.vinsLandmarkMigration) {
                // Do not pin a journaled writable vector during subsequent edits.
                const auto outgoing=store.inFrame(out.removed);
                for(const auto& key:outgoing) {
                    const auto& observation=*store.find(key);
                    if(store.landmarks_.at(observation.landmark).anchor.frameId==out.removed.value()) continue;
                    if(observation.use==ObservationUse::LiveFactor) {
                        discarded.push_back({observation.factorId,FactorKind::Visual,FactorLifecycle::Rejected,"outgoing image observation removed"});
                        WindowJournal::erase(graph.factors,observation.factorId,log);
                        ++out.droppedVisualFactors;
                    }
                    store.eraseObservation(key,log);
                }
            }
            if(graph.prior!=incomingPrior) { error="chart preparation replaced the frozen prior"; return false; }
            if(incomingPrior) for(size_t i=0;i<incomingPrior->keys().size();++i) {
                const auto block=graph.blocks.find(incomingPrior->keys()[i]);
                if(block==graph.blocks.end() || block->second.value.size()!=protectedValues[i].size()
                    || !(block->second.value.array()==protectedValues[i].array()).all()) {
                    error="chart preparation changed a prior-coupled coordinate"; return false;
                }
            }
            out.resetPriorUnchanged=true;
            return true;
        }
        bool SlidingWindowManager::promotionWouldBeMarginalized(const KeypointIdentifier& anchor,
            const std::vector<KeypointIdentifier>& support) const {
            if(!needsMarginalization()) return false;
            if(options_.vinsLandmarkMigration) {
                const auto outgoing=choosePolicy()==MarginalizationPolicy::MARGIN_OLD?order_.front():order_[size()-2];
                std::set<KeypointIdentifier> surviving;
                for(const auto& key:support) if(key.frameId!=outgoing.value()&&!landmarks_.consumed(key))surviving.insert(key);
                return surviving.size()<2;
            }

            const auto policy=choosePolicy();
            const auto outgoing=policy==MarginalizationPolicy::MARGIN_OLD?order_.front():order_[size()-2];
            if(anchor.frameId==outgoing.value()) return true;
            if(policy!=MarginalizationPolicy::MARGIN_OLD || !options_.preserveOldestVisualInformation) return false;
            for(const auto& key:support) if(key.frameId==outgoing.value() && !landmarks_.consumed(key)) return true;
            return false;
        }
        MarginalizationReport SlidingWindowManager::marginalize(MarginalizationPolicy policy, const LandmarkReanchorHook& reanchor) {
            return marginalizeImpl(policy,reanchor,false);
        }
        MarginalizationReport SlidingWindowManager::marginalizeImpl(MarginalizationPolicy policy,
            const LandmarkReanchorHook& reanchor,bool checkpointed,WindowJournal* log) {
            // Phase 1: select the victim without editing the live graph. OLD is the
            // chronological front; SECOND_NEW is index size()-2, never the latest state.
            MarginalizationReport out; out.policy = policy;
            if (!needsMarginalization()) { out.message = "window has no overflow"; return out; }
            struct FactorIdGuard {
                FactorId& value; FactorId saved; bool committed=false;
                explicit FactorIdGuard(FactorId& id):value(id),saved(id) {}
                ~FactorIdGuard() { if(!committed) value=saved; }
            } idGuard(nextFactorId_);
            out.removed = policy == MarginalizationPolicy::MARGIN_OLD ? order_.front() : order_[size() - 2];
            out.landmarksBefore=landmarks_.size(); out.removedKeyframe=frames_.epochs_.at(out.removed).keyframe;
            const auto stageMs=[](auto start) { return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(); };
            const auto copyStarted=std::chrono::steady_clock::now();
            // In a journaled step the private writer retains the same nodes.
            // Public calls, custom reanchoring and VINS migration stay isolated.
            BackendGraph detached;
            LandmarkStore detachedStore;
            FrameStore detachedFrames;
            const auto& departing=landmarks_.inFrame(out.removed);
            out.removedObservations.assign(departing.begin(),departing.end());
            if(!log) {
                detached.blocks=graph_.blocks;
                detached.prior=graph_.prior;
                if(checkpointed && !reanchor) {
                    detached.factors.swap(graph_.factors);
                    detachedStore=std::move(landmarks_);
                } else {
                    detached.factors=graph_.factors;
                    detachedStore=landmarks_;
                }
                detachedFrames=frames_;
            }
            auto& candidate=log?graph_:detached;
            auto& candidateLandmarks=log?landmarks_:detachedStore;
            auto& candidateFrames=log?frames_:detachedFrames;
            out.topologyCopyMs=stageMs(copyStarted);
            // Parameter vectors are copied, while immutable cost/manifold/prior objects
            // are shared. Hooks must replace costs rather than mutate shared objects.
            if (reanchor) {
                try {
                    if (!reanchor(out.removed, candidate, out.message)) return out;
                }
                catch (const std::exception& e) { out.message = e.what(); return out; }
                if (candidate.blocks.size() != graph_.blocks.size() || candidate.factors.size() != graph_.factors.size()
                    || candidate.prior != graph_.prior) {
                    out.message = "reanchor may not add/drop blocks/factors or replace FEJ prior"; return out;
                }
                std::set<BlockKey> priorKeys;
                // Changing a prior-coupled rho would change the meaning of a frozen
                // Jacobian column. Until explicit coordinate transport exists, reject it.
                if (graph_.prior) priorKeys.insert(graph_.prior->keys().begin(), graph_.prior->keys().end());
                for (const auto& item : graph_.blocks) 
                {
                    const auto found = candidate.blocks.find(item.first);
                    if (found == candidate.blocks.end()) { out.message = "reanchor changed parameter identities"; return out; }
                    const auto& a = item.second; const auto& b = found->second;
                    if (a.key != b.key || a.value.size() != b.value.size() || a.manifold != b.manifold || a.constant != b.constant
                        || a.lower.size() != b.lower.size() || a.upper.size() != b.upper.size()
                        || (a.lower.size() && !(a.lower.array() == b.lower.array()).all())
                        || (a.upper.size() && !(a.upper.array() == b.upper.array()).all())) {
                        out.message = "reanchor changed parameter layout/configuration"; return out;
                    }
                    const bool changed = a.owner != b.owner || !(a.value.array() == b.value.array()).all();
                    if(changed && landmarks_.find(LandmarkId(a.key.id)) && a.key.kind==BlockKind::Landmark) {
                        out.message="legacy graph-only hook cannot change managed landmark geometry"; return out;
                    }
                    if (changed && (a.key.kind != BlockKind::Landmark || priorKeys.count(a.key)
                        || !a.owner || *a.owner != out.removed || !b.owner || *b.owner == out.removed || !frames_.epochs_.count(*b.owner))) {
                        out.message = "unsafe reanchor: only outgoing, non-prior landmarks may change anchor"; return out;
                    }
                }
                for (const auto& item : graph_.factors) {
                    auto f = candidate.factors.find(item.first);
                    // Reanchoring changes representation, not the underlying evidence.
                    // It cannot silently drop a measurement, change its loss, or reset NIS.
                    if (f == candidate.factors.end() || f->second.id != item.second.id || f->second.kind != item.second.kind
                        || f->second.loss != item.second.loss || f->second.nisThreshold != item.second.nisThreshold
                        || f->second.lifecycle != item.second.lifecycle || f->second.solveEnabled != item.second.solveEnabled
                        || f->second.sensorEpoch != item.second.sensorEpoch) {
                        out.message = "reanchor changed measurement identity/lifecycle/weight"; return out;
                    }
                    // Recompute owner dependencies after geometry layer replaces the visual residual's anchor.
                    std::set<StateId> deps;
                    if (f->second.sensorEpoch.isInitialised()) deps.insert(f->second.sensorEpoch);
                    for (auto k : f->second.keys) {
                        if (k.isState()) deps.insert(StateId(k.id));
                        auto p = candidate.blocks.find(k);
                        if (p != candidate.blocks.end() && p->second.owner) deps.insert(*p->second.owner);
                    }
                    f->second.epochs.assign(deps.begin(), deps.end());
                }
                if (!candidate.valid(&out.message)) return out;
                // Verify nominal residual equivalence at the accepted solution. This is
                // a safety check, not a proof of the geometry layer's reanchor Jacobians.
                for (const auto& item : graph_.factors) {
                    const auto& a = item.second; const auto& b = candidate.factors.at(item.first);
                    if (a.cost->num_residuals() != b.cost->num_residuals()) { out.message = "reanchor changed residual dimension"; return out; }
                    if (!item.second.participates()) continue;
                    std::vector<const double*> xa, xb;
                    for (auto k : a.keys) xa.push_back(graph_.blocks.at(k).value.data());
                    for (auto k : b.keys) xb.push_back(candidate.blocks.at(k).value.data());
                    Eigen::VectorXd ra(a.cost->num_residuals()), rb(b.cost->num_residuals());
                    if (!a.cost->Evaluate(xa.data(), ra.data(), nullptr) || !b.cost->Evaluate(xb.data(), rb.data(), nullptr)
                        || !ra.allFinite() || !rb.allFinite() || (ra - rb).norm() > 1e-7 * (1.0 + ra.norm())) {
                        out.message = "reanchor did not preserve the measurement residual at the accepted state"; return out;
                    }
                }
            }
            std::map<LandmarkId,std::string> reanchorReasons;
            if(!options_.vinsLandmarkMigration&&policy==MarginalizationPolicy::MARGIN_OLD
                && !reanchorOutgoing(out.removed,candidate,candidateLandmarks,out.reanchoredLandmarks,out.message,&reanchorReasons)) return out;
            // 在旧 rho/观测仍完整时捕获迁移几何，而不是等 Schur 把 use 改成 Absorbed 后再查支持。
            // 捕获只针对 OLD 退出且锚在退出帧上的成熟路标；显式固定/特殊边界 rho 不迁移以免悄悄放松调用者约束。
            std::vector<LandmarkEstimate> migrationGeometry;
            if(options_.vinsLandmarkMigration&&policy==MarginalizationPolicy::MARGIN_OLD) for(const auto& item:candidateLandmarks.landmarks_) {
                if(!item.second.initialized||item.second.anchor.frameId!=out.removed.value())continue;
                const auto& coordinate=candidate.blocks.at({BlockKind::Landmark,item.first.value()});
                if(coordinate.constant||coordinate.lower.size()!=1||coordinate.upper.size()!=1
                    ||coordinate.lower[0]!=options_.minInverseDepth||coordinate.upper[0]!=options_.maxInverseDepth) {
                    // A caller's fixed/chart-specific constraint has no defined
                    // transport to the fresh range. Retire it, never silently relax it.
                    reanchorReasons[item.first]="vins_explicit_depth_constraint";continue;
                }
                LandmarkEstimate saved;saved.metadata=item.second;Eigen::Vector3d world;
                if(!pointWorld(candidate,candidateLandmarks,item.first,world,out.message))return out;
                saved.pointWorld=world;
                // 迁移输入视图必须存活、未 consumed、所属帧视觉未 Invalid；TrackingOnly 可用，
                // LiveFactor 则还要求对应因子确实 participates。Rejected 或失去活动因子的视图不能算有效深度支持。
                for(const auto& key:candidateLandmarks.ofLandmark(item.first)) {
                    const auto& view=*candidateLandmarks.find(key);
                    if(key.frameId==out.removed.value()||candidateLandmarks.consumed(key)
                        ||candidateFrames.epochs_.at(StateId(key.frameId)).visual==SensorHealth::Invalid)continue;
                    const auto factor=candidate.factors.find(view.factorId);
                    if(view.use==ObservationUse::TrackingOnly||(view.use==ObservationUse::LiveFactor
                        &&factor!=candidate.factors.end()&&factor->second.participates()))saved.observations.push_back(view);
                }
                // 至少保留两条可用视图才保存迁移候选；不足时报告原因并走退役，
                // 并不表示旧视觉信息全部丢弃：旧 rho 及关联活动残差仍按下面的 Schur 过程投影到存活状态/标定先验。
                if(saved.observations.size()>=2)migrationGeometry.push_back(std::move(saved));
                else reanchorReasons[item.first]="vins_insufficient_surviving_views";
            }
            std::vector<FactorEvent> discarded;
            if(!prepareEviction(out,candidate,candidateLandmarks,candidateFrames,discarded,reanchorReasons,out.message,log)) return out;
            std::set<LandmarkId> outgoingTracks;
            for(const auto& key:candidateLandmarks.inFrame(out.removed)) {
                const auto* view=candidateLandmarks.find(key);
                if(view) outgoingTracks.insert(view->landmark);
            }
            // Capture live support BEFORE Schur marks it absorbed. Otherwise the
            // retirement log would falsely report no surviving measurements.
            for(auto track:outgoingTracks) {
                const auto found=candidateLandmarks.landmarks_.find(track);
                if(found==candidateLandmarks.landmarks_.end() || found->second.anchor.frameId!=out.removed.value()) continue;
                const auto& item=*found;
                MarginalizationReport::Retirement detail; detail.id=item.first; detail.anchor=item.second.anchor;
                detail.initialized=item.second.initialized;
                uint64_t lastObservedEpoch=0;
                for(const auto& key:candidateLandmarks.ofLandmark(item.first)) {
                    if(key.frameId!=lastObservedEpoch) { ++detail.observedEpochs; lastObservedEpoch=key.frameId; }
                    if(key.frameId==out.removed.value()) continue;
                    const auto observation=candidateLandmarks.find(key);
                    if(observation->use==ObservationUse::Absorbed) ++detail.survivingAbsorbed;
                    else if(observation->use==ObservationUse::TrackingOnly) ++detail.survivingTracking;
                    else {
                        const auto factor=candidate.factors.find(observation->factorId);
                        if(factor!=candidate.factors.end() && factor->second.lifecycle==FactorLifecycle::Active) ++detail.survivingLive;
                    }
                }
                if(!detail.initialized) { ++out.retiredSeeds; detail.reason="uninitialized_anchor_evicted"; }
                else {
                    ++out.retiredMature; if(detail.survivingLive) ++out.retiredMatureWithLiveViews;
                    const auto why=reanchorReasons.find(item.first);
                    detail.reason=why!=reanchorReasons.end()?why->second:!options_.autoReanchorLandmarks
                        ?"anchor_evicted_reanchor_disabled":"anchor_evicted_sensor_invalid";
                    if(why==reanchorReasons.end() && !detail.survivingLive && !detail.survivingAbsorbed &&
                        !detail.survivingTracking) detail.reason="no_surviving_observation";
                }
                out.retirements.push_back(std::move(detail));
            }
            std::vector<FactorEvent> consumedEvents,pendingEvents;
            // 消元集由 owner 选出退出 pose、speedBias 及仍以该帧为锚的 rho。
            // 全局标定/重力无此 owner 因而存活；根据视觉保留策略还可能加入与退出帧真正残差关联的其他 rho。
            std::set<BlockKey> eliminate;
            // Phase 2: ownership selects Pose, SpeedBias, and any tracks still anchored
            // to the victim. Global T_BR/T_BL/td blocks have no owner and survive.
            for (const auto& p : candidate.blocks) if (p.second.owner && *p.second.owner == out.removed) eliminate.insert(p.first);
            if(!options_.vinsLandmarkMigration&&policy==MarginalizationPolicy::MARGIN_OLD && options_.preserveOldestVisualInformation) {
                // Keep ALL outgoing visual evidence. Eliminate incident ranges
                // too, so retained ranges do not become mutually coupled through
                // the separator prior. SECOND_NEW still discards redundant views.
                for(const auto& key:candidateLandmarks.inFrame(out.removed)) {
                    const auto observation=candidateLandmarks.find(key);
                    if(observation->use==ObservationUse::Absorbed || candidateLandmarks.consumed(key)) {
                        ++out.ignoredAbsorbedIncidentObservations; continue;
                    }
                    // Metadata incidence is not measurement incidence. An old,
                    // consumed ray belongs to the prior, not a freshly created rho.
                    // Only an actually participating bound visual cost may cause
                    // this additional range elimination; owners were handled above.
                    // 元数据仍提及旧帧不等于存在新的测量依赖；只有当前活动视觉残差实际含该 pose 和 rho，
                    // 才据此额外消元。已消费旧射线属于旧先验，不能让它触发新 rho 的无根据消除。
                    if(observation->use!=ObservationUse::LiveFactor) continue;
                    const auto factor=candidate.factors.find(observation->factorId);
                    if(factor==candidate.factors.end() || !factor->second.participates()) continue;
                    const auto point=candidateLandmarks.find(observation->landmark);
                    const BlockKey rho{BlockKind::Landmark,point->id.value()};
                    if(point->initialized && factor->second.kind==FactorKind::Visual
                        && std::find(factor->second.keys.begin(),factor->second.keys.end(),rho)!=factor->second.keys.end()
                        && std::find(factor->second.keys.begin(),factor->second.keys.end(),BlockKey::pose(out.removed))!=factor->second.keys.end()) {
                        if(eliminate.insert(rho).second) ++out.liveIncidentRanges;
                    }
                }
            }
            for(const auto& key:eliminate) if(key.kind==BlockKind::Landmark) {
                const auto point=candidateLandmarks.find(LandmarkId(key.id));
                if(point && point->lastInitializedFrame==order_.back().value()) ++out.sameFrameRangeEliminations;
            }
            // Unreanchored tracks are retired together with ALL live measurements, preserving pose/calibration
            // information through Schur, without reusing the same observations in a fresh track.
            if(!options_.preserveLidarInformation) {
                // The outgoing costs already participated in the accepted window solve.
                // Discard only LiDAR costs incident to eliminated variables, on the
                // private staging graph. Keep live-frame costs and the existing prior.
                for(auto it=candidate.factors.begin();it!=candidate.factors.end();) {
                    const auto& factor=it->second;
                    const bool incident=std::any_of(factor.keys.begin(),factor.keys.end(),
                        [&](const BlockKey& key) { return eliminate.count(key)!=0; });
                    if(factor.kind==FactorKind::Lidar && factor.participates() && incident) {
                        discarded.push_back({it->first,FactorKind::Lidar,FactorLifecycle::Rejected,
                            "LiDAR information discarded at eviction: preserve_lidar_information=false"});
                        ++out.discardedLidarFactors;
                        it=WindowJournal::erase(candidate.factors,it,log);
                    } else ++it;
                }
            }
            // 在候选图上线性化所有触及 eliminate 的活动残差，并恰好合入一次旧先验。
            // 消去深度并非抛弃它的全部历史贡献：对存活位姿、速度偏置、标定等分隔变量的约束进入新先验。
            auto result = marginalizer_.compute(candidate, eliminate);
            if (!result.success) { out.message = result.message; return out; }
            consumedEvents.reserve(result.consumed.size());
            for(auto id:result.consumed) {
                const auto& factor=candidate.factors.at(id);
                consumedEvents.push_back({id,factor.kind,FactorLifecycle::Marginalized,"absorbed into fixed-linearization prior"});
            }
            candidate.prior = result.prior;
            out.priorReused=result.priorReused;
            if(candidate.prior) for(auto key:candidate.prior->keys()) if(key.kind==BlockKind::Landmark) ++out.priorLandmarks;
            // Phase 3: remove exactly the costs absorbed into the new prior. Leaving them
            // active would count the same measurements twice on the next solve.
            // 被 Schur 消费的非线性残差必须移除，同时将相应观测标成已吸收，
            // 否则下一次优化会同时使用原测量与其先验摘要，造成重复计数。
            for (auto id : result.consumed) {
                candidateLandmarks.factorRemoved(id,true,log); WindowJournal::erase(candidate.factors,id,log);
            }
            for (auto it = candidate.factors.begin(); it != candidate.factors.end();) {
                bool touches = std::find(it->second.epochs.begin(), it->second.epochs.end(), out.removed) != it->second.epochs.end();
                // compute() already selected and consumed every participating
                // row incident on eliminate. Only inactive rows still need
                // the key lookup. Epoch-only dependencies remain mandatory.
                if(!touches && !it->second.participates())
                    for(auto k:it->second.keys) if(eliminate.count(k)) { touches=true; break; }
                if (touches && it->second.participates()) {
                    // An active metadata dependency without an eliminated graph connection
                    // indicates an inconsistent factor contract; fail rather than lose it.
                    out.message = "active dependency was not consumed by marginalizer"; return out;
                }
                if (touches) {
                    if(it->second.lifecycle==FactorLifecycle::Pending)
                        pendingEvents.push_back({it->first,it->second.kind,FactorLifecycle::Rejected,"dependency evicted before activation"});
                    it = WindowJournal::erase(candidate.factors,it,log);
                } else ++it;
            }
            // 先移除所有旧坐标，再调用 VINS 迁移。即使新 rho 复用同一逻辑 track ID，
            // 它也不能与冻结先验中的旧 rho 同时存在；迁移函数会再次检查这个前置条件。
            for (auto k : eliminate) candidate.blocks.erase(k);
            if(options_.vinsLandmarkMigration&&policy==MarginalizationPolicy::MARGIN_OLD
                &&!migrateVinsDepths(migrationGeometry,out,candidate,candidateLandmarks,candidateFrames,out.message))return out;
            if(!options_.vinsLandmarkMigration&&policy==MarginalizationPolicy::MARGIN_OLD && options_.preserveOldestVisualInformation && options_.preserveSchurTrackIds) {
                for(auto key:eliminate) if(key.kind==BlockKind::Landmark) {
                    auto point=candidateLandmarks.landmarks_.find(LandmarkId(key.id));
                    if(point==candidateLandmarks.landmarks_.end()) continue;
                    std::vector<KeypointIdentifier> surviving;
                    for(const auto& view:candidateLandmarks.ofLandmark(point->first))
                        if(view.frameId!=out.removed.value()) surviving.push_back(view);
                    if(surviving.empty()) continue;
                    const auto previous=point->second.anchor;
                    const auto newest=*std::max_element(surviving.begin(),surviving.end());
                    auto& p=point->second;
                    MarginalizationReport::TrackTransition event;
                    event.id=p.id; event.oldAnchor=previous; event.newAnchor=newest;
                    event.action="schur_to_seed"; event.reason="historical_visual_information_absorbed";
                    event.previousTransitionFrame=p.lastTransitionFrame; event.survivingViews=surviving.size();
                    // 严格保留信息模式下可留下轨迹身份作为休眠种子，旧优化坐标已消失。
                    // 所有旧观测（包括隐式锚）记为 Absorbed，未来需要真正新视图才能重新初始化深度。
                    if(log) log->tracks.push_back(p);
                    p.initialized=false; p.anchor=newest; p.anchorBearing=candidateLandmarks.find(newest)->bearing;
                    for(const auto& view:candidateLandmarks.ofLandmark(p.id)) {
                        // The old anchor ray was implicit in every consumed
                        // reprojection factor, even though it had no own residual.
                        auto& v=candidateLandmarks.observations_.at(view);
                        if(log) log->edit(v);
                        candidateLandmarks.markConsumed(view,log);
                        v.use=ObservationUse::Absorbed;
                    }
                    p.lastTransitionFrame=order_.back().value(); ++p.demotionCount;
                    event.initializations=p.initializationCount; event.resets=p.resetCount; event.demotions=p.demotionCount;
                    out.trackTransitions.push_back(std::move(event)); out.schurPreservedTracks.push_back(p.id);
                    // This identity survives; its OLD optimization coordinate did
                    // not. Exclude it from true retirement statistics/receipts.
                    out.retirements.erase(std::remove_if(out.retirements.begin(),out.retirements.end(),[&](const auto& detail) {
                        if(detail.id!=p.id) return false;
                        if(detail.initialized) { --out.retiredMature; if(detail.survivingLive) --out.retiredMatureWithLiveViews; }
                        else --out.retiredSeeds;
                        return true;
                    }),out.retirements.end());
                }
            }
            for(const auto& item:candidate.factors) if(item.second.kind==FactorKind::Imu
                && item.second.lifecycle==FactorLifecycle::Active) {
                if(item.second.solveEnabled) ++out.activeImuFactors; else ++out.suppressedImuFactors;
            }
            // Geometry, observations, frame payloads, and graph commit as one value.
            // This includes uninitialized tracks, which have no optimization block.
            std::vector<LandmarkId> retired;
            std::set<LandmarkId> retirementCandidates=outgoingTracks;
            for(auto key:eliminate) if(key.kind==BlockKind::Landmark) retirementCandidates.insert(LandmarkId(key.id));
            for(auto track:retirementCandidates) {
                const auto found=candidateLandmarks.landmarks_.find(track);
                if(found==candidateLandmarks.landmarks_.end()) continue;
                const auto& item=*found;
                const bool removedRange=item.second.initialized && eliminate.count({BlockKind::Landmark,item.first.value()})
                    &&!candidate.blocks.count({BlockKind::Landmark,item.first.value()});
                if(item.second.anchor.frameId!=out.removed.value() && !removedRange) continue;
                retired.push_back(item.first);
                if(removedRange && item.second.anchor.frameId!=out.removed.value()) {
                    // Strict retirement mode also removes incident ranges whose
                    // implicit anchor survived. They must not retain a missing rho.
                    MarginalizationReport::Retirement detail; detail.id=item.first;
                    detail.anchor=item.second.anchor; detail.initialized=true;
                    detail.reason="incident_range_schur_retired"; ++out.retiredMature;
                    out.retirements.push_back(std::move(detail));
                }
            }
            // Drop the outgoing bucket first. Cross-frame removals no longer
            // detach and repeatedly compact that same departing array.
            candidateLandmarks.eraseFrame(out.removed,log);
            for(auto id:retired) {
                const auto& keys=candidateLandmarks.ofLandmark(id);
                out.removedObservations.insert(out.removedObservations.end(),keys.begin(),keys.end());
                candidateLandmarks.eraseLandmark(id,candidateLandmarks.landmarks_.at(id).initialized,log);
                out.retiredLandmarks.push_back(id);
            }
            out.landmarksAfter=candidateLandmarks.size();
            if(!retired.empty()) std::sort(out.removedObservations.begin(),out.removedObservations.end());
            std::optional<SlidingWindowManager> isolated;
            if(!log) isolated.emplace(SlidingWindowManager(*this,std::move(candidate),std::move(candidateLandmarks),std::move(candidateFrames)));
            auto& staged=log?*this:*isolated;
            staged.frames_.erase(out.removed);
            staged.order_.erase(std::find(staged.order_.begin(),staged.order_.end(),out.removed));
            const auto validationStarted=std::chrono::steady_clock::now();
            if(log) {
                if(!staged.validateEviction(*log,out)) return out;
                out.incrementalValidation=true;
            }
            out.audited=log && log->audit;
            if((!log || out.audited) && !staged.valid(out.message)) return out;
            out.topologyValidationMs=stageMs(validationStarted);
            // Phase 4: publish terminal events, then replace topology and chronological
            // membership. No Ceres Problem may still reference the replaced value buffers.
            // Replayed native edges were removed BEFORE Schur selection. Opaque
            // external edges use the prior bridge instead; never do both.
            for(auto& event:discarded) staged.recordEvent(std::move(event));
            for(auto& event:consumedEvents) staged.recordEvent(std::move(event));
            for(auto& event:pendingEvents) staged.recordEvent(std::move(event));
            if(!log) *this=std::move(staged);
            idGuard.committed=true;
            out.consumedFactors = result.consumed.size(); out.eliminatedDimension = result.eliminatedDimension;
            out.retainedDimension = result.retainedDimension; out.priorRank = result.priorRank;
            out.linearizeMs=result.linearizeMs; out.schurMs=result.schurMs; out.priorMs=result.priorMs;
            out.linearization=result.linearization;
            out.scalarSchurLandmarks=result.scalarSchurLandmarks;
            out.formation=result.formation;
            out.retiredBlocks.assign(eliminate.begin(), eliminate.end()); out.success = true; 
            return out;
        }
    }
}
