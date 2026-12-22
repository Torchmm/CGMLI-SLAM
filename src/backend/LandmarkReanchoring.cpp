/*
 * 中文阅读导引：LandmarkReanchoring.cpp
 * 滑窗退出时的逆距离坐标处理：严格重锚信息等价审计，以及显式启用的 VINS 风格深度迁移。
 * 单位 anchor bearing 配合 rho 表示相机射线距离的倒数，不是通用相机的 1/Z；世界点由 T_WC*(bearing/rho) 得到。
 * 严格重锚还要比较世界点导数及传输后的 H/b，名义三维点相同不足以证明一维坐标变换等价。
 * VINS 迁移先完整消去旧 rho，再将旧点投影到存活测量射线并重建新坐标；这是受控测量复用，不宣称完整联合先验精确搬运。
 */
#include "SlidingWindowManager.hpp"
#include "WindowVisualFactor.hpp"
#include <algorithm>
#include <cmath>
#include <tuple>
#include <cstdlib>
#include <cstring>
#include <glog/logging.h>

namespace cgmli { namespace backend {
namespace {
bool evaluate(const FactorRecord& factor,const BackendGraph& graph,BlockKey changed,double value,
    Eigen::VectorXd& residual) {
    std::vector<const double*> parameters;
    for(auto key:factor.keys) parameters.push_back(key==changed?&value:graph.blocks.at(key).value.data());
    residual.resize(factor.cost->num_residuals());
    return factor.cost->Evaluate(parameters.data(),residual.data(),nullptr) && residual.allFinite();
}
}
// 等价性验证分三层：名义世界点、世界点切向导数、传输后的信息矩阵/梯度。
// 按块比较避免强无关先验掩盖弱方向的信息变化；返回 true 表示审计可计算，equivalent 才表示候选通过。
bool checkReanchorInformation(const WindowLandmark& oldLandmark,const WindowObservation& oldAnchor,
    const WindowLandmark& newLandmark,const WindowObservation& newAnchor,const FrameStore& frames,
    const BackendGraph& before,const BackendGraph& after,const BackendOptions& options,
    ReanchorInformationReport& report,std::string& error) {
    report=ReanchorInformationReport(); error.clear();
    if(oldLandmark.id!=newLandmark.id || !oldLandmark.initialized || !newLandmark.initialized
        || !(oldAnchor.key==oldLandmark.anchor) || !(newAnchor.key==newLandmark.anchor)
        || oldAnchor.landmark!=oldLandmark.id || newAnchor.landmark!=oldLandmark.id) {
        error="reanchor audit requires the same initialized physical landmark"; return false;
    }
    const BlockKey rho{BlockKind::Landmark,oldLandmark.id.value()};
    const auto incident=[&](const BackendGraph& graph) {
        std::vector<FactorId> ids;
        for(const auto& item:graph.factors) if(item.second.lifecycle==FactorLifecycle::Active
            && std::find(item.second.keys.begin(),item.second.keys.end(),rho)!=item.second.keys.end()) ids.push_back(item.first);
        return ids;
    };
    auto oldGraph=before,newGraph=after;
    Marginalizer marginalizer(options); LinearizedSystem oldSystem,newSystem;
    if(!marginalizer.linearize(oldGraph,incident(oldGraph),true,true,oldSystem,error)
        || !marginalizer.linearize(newGraph,incident(newGraph),true,true,newSystem,error)) return false;
    std::set<BlockKey> keys(oldSystem.keys.begin(),oldSystem.keys.end());
    keys.insert(newSystem.keys.begin(),newSystem.keys.end()); keys.insert(rho);
    keys.insert(BlockKey::pose(StateId(oldLandmark.anchor.frameId)));
    keys.insert(BlockKey::pose(StateId(newLandmark.anchor.frameId)));
    keys.insert(BlockKey{BlockKind::CameraExtrinsic,0});
    if(before.blocks.count({BlockKind::CameraTimeOffset,0})) keys.insert(BlockKey{BlockKind::CameraTimeOffset,0});
    std::map<BlockKey,int> offsets; int columns=0;
    for(auto key:keys) {
        const auto a=before.blocks.find(key),b=after.blocks.find(key);
        if(a==before.blocks.end() || b==after.blocks.end() || a->second.value.size()!=b->second.value.size()
            || a->second.tangentSize()!=b->second.tangentSize() || a->second.manifold!=b->second.manifold) {
            error="reanchor audit parameter layouts differ"; return false;
        }
        if(key!=rho && (a->second.owner!=b->second.owner || !(a->second.value.array()==b->second.value.array()).all())) {
            error="reanchor audit may not change another physical state"; return false;
        }
        offsets[key]=columns; report.keys.push_back(key); report.offsets.push_back(columns);
        report.sizes.push_back(a->second.tangentSize()); columns+=a->second.tangentSize();
    }
    const auto embed=[&](const LinearizedSystem& system,Eigen::MatrixXd& H,Eigen::VectorXd& b) {
        H=Eigen::MatrixXd::Zero(columns,columns); b=Eigen::VectorXd::Zero(columns);
        for(size_t i=0;i<system.keys.size();++i) {
            b.segment(offsets.at(system.keys[i]),system.sizes[i])=system.b.segment(system.offsets[i],system.sizes[i]);
            for(size_t j=0;j<system.keys.size();++j)
                H.block(offsets.at(system.keys[i]),offsets.at(system.keys[j]),system.sizes[i],system.sizes[j])
                    =system.H.block(system.offsets[i],system.offsets[j],system.sizes[i],system.sizes[j]);
        }
    };
    embed(oldSystem,report.oldInformation,report.oldGradient); embed(newSystem,report.newInformation,report.newGradient);
    const auto point=[&](const WindowLandmark& landmark,const WindowObservation& anchor,
        const BackendGraph& graph,Eigen::Vector3d& value) {
        const auto block=graph.blocks.find(rho);
        if(block==graph.blocks.end() || block->second.value.size()!=1 || block->second.value[0]<=0) return false;
        kinematics::Transformation camera;
        if(!frames.cameraPose(graph,StateId(landmark.anchor.frameId),landmark.anchor.cameraIndex,camera,error)) return false;
        const auto td=graph.blocks.find({BlockKind::CameraTimeOffset,0});
        const double dt=anchor.referenceTimeOffset-(td==graph.blocks.end()?anchor.referenceTimeOffset:td->second.value[0]);
        const Eigen::Vector3d u=anchor.bearingVelocity*dt; const double a=u.norm();
        const Eigen::Vector3d direction=a<1e-8?(landmark.anchorBearing+u).normalized()
            :Eigen::Vector3d(std::cos(a)*landmark.anchorBearing+(std::sin(a)/a)*u);
        value=camera.C()*(direction/block->second.value[0])+camera.r(); return value.allFinite();
    };
    Eigen::Vector3d oldPoint,newPoint;
    if(!point(oldLandmark,oldAnchor,before,oldPoint) || !point(newLandmark,newAnchor,after,newPoint)) {
        error="reanchor audit cannot evaluate world geometry"; return false;
    }
    report.pointError=(oldPoint-newPoint).norm()/std::max(1.0,oldPoint.norm());
    const auto derivative=[&](const WindowLandmark& landmark,const WindowObservation& anchor,
        BackendGraph& graph,Eigen::MatrixXd& J) {
        J=Eigen::MatrixXd::Zero(3,columns);
        for(size_t k=0;k<report.keys.size();++k) {
            const auto key=report.keys[k];
            if(key!=rho && key!=BlockKey::pose(StateId(landmark.anchor.frameId))
                && key!=BlockKey{BlockKind::CameraExtrinsic,0} && key!=BlockKey{BlockKind::CameraTimeOffset,0}) continue;
            auto& block=graph.blocks.at(key); const Eigen::VectorXd saved=block.value;
            const int tangent=block.tangentSize();
            for(int c=0;c<tangent;++c) {
                const double h=key==rho?std::min(1e-6,saved[0]*1e-3):1e-6;
                Eigen::VectorXd step=Eigen::VectorXd::Zero(tangent),plus=saved,minus=saved;
                if(block.manifold) {
                    step[c]=h;
                    if(!block.manifold->Plus(saved.data(),step.data(),plus.data())) return false;
                    step[c]=-h;
                    if(!block.manifold->Plus(saved.data(),step.data(),minus.data())) return false;
                } else { plus[c]+=h; minus[c]-=h; }
                Eigen::Vector3d p,m;
                block.value=plus; const bool pOk=point(landmark,anchor,graph,p);
                block.value=minus; const bool mOk=point(landmark,anchor,graph,m);
                block.value=saved;
                if(!pOk || !mOk) return false;
                J.col(report.offsets[k]+c)=(p-m)/(2*h);
            }
        }
        return J.allFinite();
    };
    if(!derivative(oldLandmark,oldAnchor,oldGraph,report.oldPointJacobian)
        || !derivative(newLandmark,newAnchor,newGraph,report.newPointJacobian)) {
        error="reanchor audit cannot differentiate world geometry"; return false;
    }
    const int depthColumn=offsets.at(rho);
    const Eigen::Vector3d depthDirection=report.oldPointJacobian.col(depthColumn);
    if(depthDirection.squaredNorm()<1e-16) { error="singular inverse-range chart"; return false; }
    // Other states retain their physical tangent coordinates. The best possible
    // scalar rho transport removes only the component along the OLD anchor ray.
    // Any remaining component proves that a fixed-bearing 1D chart swap is not
    // a local coordinate change, even though its nominal point happens to agree.
    report.oldFromNew=Eigen::MatrixXd::Identity(columns,columns);
    report.oldFromNew.row(depthColumn)+=depthDirection.transpose()
        *(report.newPointJacobian-report.oldPointJacobian)/depthDirection.squaredNorm();
    const Eigen::MatrixXd transportedH=report.oldFromNew.transpose()*report.oldInformation*report.oldFromNew;
    const Eigen::VectorXd transportedB=report.oldFromNew.transpose()*report.oldGradient;
    report.pointDerivativeError=(report.oldPointJacobian*report.oldFromNew-report.newPointJacobian).norm()
        /std::max(1.0,report.newPointJacobian.norm());
    // Check blocks separately so a strong unrelated prior cannot hide a weak
    // direction's lost information in a single whole-matrix relative norm.
    for(size_t i=0;i<report.keys.size();++i) {
        const int oi=report.offsets[i],si=report.sizes[i];
        report.gradientError=std::max(report.gradientError,
            (transportedB.segment(oi,si)-report.newGradient.segment(oi,si)).norm()
            /std::max(1.0,transportedB.segment(oi,si).norm()));
        for(size_t j=0;j<report.keys.size();++j) {
            const int oj=report.offsets[j],sj=report.sizes[j];
            report.informationError=std::max(report.informationError,
                (transportedH.block(oi,oj,si,sj)-report.newInformation.block(oi,oj,si,sj)).norm()
                /std::max(1.0,transportedH.block(oi,oj,si,sj).norm()));
        }
    }
    // A strong image term can mask a corrupted prior even inside the
    // same block. Independently audit the historical quadratic when the
    // caller supplies a replacement prior. Keep the full-system test above.
    if(before.prior!=after.prior) {
        LinearizedSystem previous,current;
        if(!marginalizer.linearize(oldGraph,{},true,true,previous,error) ||
           !marginalizer.linearize(newGraph,{},true,true,current,error)) return false;
        Eigen::MatrixXd H0,H1; Eigen::VectorXd b0,b1;
        embed(previous,H0,b0); embed(current,H1,b1);
        H0=(report.oldFromNew.transpose()*H0*report.oldFromNew).eval();
        b0=(report.oldFromNew.transpose()*b0).eval();
        report.informationError=std::max(report.informationError,(H0-H1).norm()/std::max(1.,H0.norm()));
        report.gradientError=std::max(report.gradientError,(b0-b1).norm()/std::max(1.,b0.norm()));
    }
    report.equivalent=report.oldFromNew.allFinite() && std::abs(report.oldFromNew(depthColumn,depthColumn))>1e-10
        && report.pointError<=1e-8 && report.pointDerivativeError<=1e-6
        && report.informationError<=1e-6 && report.gradientError<=1e-6;
    return true;
}
// 迁移前必须确认旧深度键已从图和先验完全消失；随后同一轨迹身份才可分配新 rho。
// 存活观测的 consumed 标记只在此显式迁移例外中解除，并重建相对新锚的视觉残差。
bool SlidingWindowManager::migrateVinsDepths(const std::vector<LandmarkEstimate>& saved,
    MarginalizationReport& report,BackendGraph& graph,LandmarkStore& store,const FrameStore& frames,std::string& error) {
    for(const auto& source:saved) {
        const auto id=source.metadata.id;const BlockKey rho{BlockKind::Landmark,id.value()};
        auto found=store.landmarks_.find(id);
        if(found==store.landmarks_.end()||!source.pointWorld||source.observations.size()<2)continue;
        // The old coordinate must have disappeared from BOTH the nonlinear graph
        // and the frozen prior before the same track ID receives a fresh range.
        if(graph.blocks.count(rho)||(graph.prior&&std::find(graph.prior->keys().begin(),graph.prior->keys().end(),rho)!=graph.prior->keys().end())) {
            error="VINS migration requires complete elimination of the old depth coordinate";return false;
        }
        const auto td=graph.blocks.find({BlockKind::CameraTimeOffset,0});
        const WindowObservation* anchor=nullptr;double newRho=0;Eigen::Vector3d newWorld;
        auto coordinate=ParameterBlock::euclidean(rho,Eigen::VectorXd::Constant(1,options_.minInverseDepth),
            StateId(source.metadata.anchor.frameId));
        coordinate.lower=Eigen::VectorXd::Constant(1,options_.minInverseDepth);
        coordinate.upper=Eigen::VectorXd::Constant(1,options_.maxInverseDepth);
        graph.blocks.emplace(rho,std::move(coordinate));
        std::vector<std::pair<KeypointIdentifier,FactorRecord>> rebuilt;
        double maxRetainedNis=0;
        // Mature depths use keyframe anchors. Non-keyframe views still constrain
        // the depth, but cannot become its reference during OLD migration.
        // 按存活视图寻找可评估的新锚；成熟深度迁移只允许关键帧作参考。
        // 把旧世界点投影到测量单位射线得到 range，再取倒数；投影可造成点位变化，不能称为精确坐标搬运。
        std::vector<const WindowObservation*> anchorCandidates;
        for(const auto& view:source.observations)anchorCandidates.push_back(&view);
        // 诊断消融：仅改变候选顺序，消元、投影和观测重建规则不变；缺省保持原策略。
        const char* newest=std::getenv("CGMLI_ABLATION_NEWEST_MIGRATION_ANCHOR");
        if(newest&&std::strcmp(newest,"1")==0)
            std::stable_sort(anchorCandidates.begin(),anchorCandidates.end(),[](const auto* a,const auto* b) {
                if(a->key.frameId!=b->key.frameId)return a->key.frameId>b->key.frameId;
                return a->key<b->key;
            });
        for(const auto* candidateView:anchorCandidates) {
            const auto& view=*candidateView;
            if(!frames.epochs_.at(StateId(view.key.frameId)).keyframe)continue;
            kinematics::Transformation camera;
            if(!frames.cameraPose(graph,StateId(view.key.frameId),view.key.cameraIndex,camera,error))return false;
            const auto direction=timeBearing(view.bearing,view.bearingVelocity,
                view.referenceTimeOffset-(td==graph.blocks.end()?view.referenceTimeOffset:td->second.value[0]));
            const Eigen::Vector3d local=camera.C().transpose()*(source.pointWorld.value()-camera.r());
            // Generalized cameras use unit bearings and inverse RANGE, not 1/Z.
            // Project onto the measured ray; no exact world-point/Jacobian equality is claimed.
            const double range=local.dot(direction);
            if(!std::isfinite(range)||range<=0)continue;
            const double candidate=1.0/range;
            if(candidate<options_.minInverseDepth||candidate>options_.maxInverseDepth)continue;
            auto replacement=source.metadata;replacement.anchor=view.key;replacement.anchorBearing=view.bearing;
            auto& block=graph.blocks.at(rho);block.owner=StateId(view.key.frameId);block.value[0]=candidate;
            // 对候选新锚重建每条其余存活视图的残差，并在候选 rho 上实际评估。
            // 投影到新锚后深度仍是待优化的初值。记录其白化残差，保留正常的求解及后验门控。
            rebuilt.clear();bool valid=true;maxRetainedNis=0;
            for(const auto& observer:source.observations)if(!(observer.key==view.key)) {
                FactorRecord cost;Eigen::VectorXd residual;
                if(!makeWindowVisualFactor(replacement,view,observer,frames,graph,options_,cost,error)
                    ||!evaluate(cost,graph,rho,candidate,residual)) {valid=false;break;}
                const double nis=residual.squaredNorm();
                if(!std::isfinite(nis)) {valid=false;break;}
                maxRetainedNis=std::max(maxRetainedNis,nis);
                rebuilt.emplace_back(observer.key,std::move(cost));
            }
            // Projection can move a point onto another camera's center or into
            // a singular spherical residual. Try another ray before publishing it.
            if(!valid) {error.clear();continue;}
            anchor=&view;newRho=candidate;newWorld=camera.C()*(direction*range)+camera.r();break;
        }
        // 所有候选均无有效新锚时删除刚创建的临时 rho，保留退役报告。
        // 此前对旧坐标的 Schur 已完成，其对分隔状态的历史信息仍在新先验中。
        if(!anchor) {
            graph.blocks.erase(rho);
            for(auto& detail:report.retirements)if(detail.id==id)
                detail.reason="vins_no_evaluable_surviving_anchor";
            continue;
        }
        auto& point=found->second;
        MarginalizationReport::TrackTransition event;
        event.id=id;event.oldAnchor=point.anchor;event.newAnchor=anchor->key;
        event.action="vins_migrate";event.reason="old_depth_eliminated_value_migrated";
        event.previousTransitionFrame=point.lastTransitionFrame;event.survivingViews=source.observations.size();
        event.pointShift=(newWorld-source.pointWorld.value()).norm();
        event.maxRetainedNis=maxRetainedNis;
        point.anchor=anchor->key;point.anchorBearing=anchor->bearing;point.initialized=true;
        ++point.resetCount;point.lastResetFrame=order_.back().value();point.lastTransitionFrame=point.lastResetFrame;
        event.initializations=point.initializationCount;event.resets=point.resetCount;event.demotions=point.demotionCount;
        if(point.resetCount>1)++report.repeatedResets;
        for(const auto& view:source.observations) {
            auto current=store.observations_.find(view.key);
            if(current==store.observations_.end()||current->second.landmark!=id) {
                error="VINS migration lost a surviving observation";return false;
            }
            // Deliberate VINS-style reuse after eliminating the old chart, not
            // independent fresh evidence or an exact transport of its joint density.
            // This exception is confined to these captured surviving observations.
            // 这组保存的存活视图是 VINS 风格复用的限定例外：解除原消费标记并回到 TrackingOnly，
            // 再由下面的新因子绑定为 LiveFactor。它们并非统计上独立的新传感器测量。
            store.byFactor_.erase(current->second.factorId);store.absorbedKeys_.erase(view.key);
            current->second.factorId=0;current->second.use=ObservationUse::TrackingOnly;
        }
        for(auto& item:rebuilt) {
            auto& cost=item.second;
            if(!nextFactorId_) {error="factor ID exhausted during VINS depth migration";return false;}
            cost.id=nextFactorId_++;cost.lifecycle=FactorLifecycle::Active;
            const auto factor=cost.id;graph.factors.emplace(factor,std::move(cost));store.bind(item.first,factor);
        }
        // 成功迁移保留路标身份并登记 reset/点位变化；从真退役计数中扣除该身份。
        // 因此生命周期日志中的 reset、demotion、retirement 应分别解释，不能把每次旧 rho 消除都算作物理点丢失。
        report.resetLandmarks.push_back(id);report.trackTransitions.push_back(std::move(event));
        report.retirements.erase(std::remove_if(report.retirements.begin(),report.retirements.end(),[&](const auto& detail) {
            if(detail.id!=id)return false;
            if(detail.initialized) {--report.retiredMature;if(detail.survivingLive)--report.retiredMatureWithLiveViews;}
            else --report.retiredSeeds;
            return true;
        }),report.retirements.end());
    }
    return true;
}
// 严格重锚是可选策略；有历史 rho 先验、已吸收观测、时间变化锚或未知外部因子时无法保证搬运，
// 因此保留普通 Schur 退出路径；候选也必须通过上述信息等价审计。
bool SlidingWindowManager::reanchorOutgoing(StateId outgoing,BackendGraph& graph,LandmarkStore& store,
    std::vector<LandmarkId>& changed,std::string& error,std::map<LandmarkId,std::string>* reasons) {
    // Opt-in candidates must also pass the physical tangent / normal-equation
    // audit below. A failed chart change falls back to ordinary Schur retirement.
    if(!options_.autoReanchorLandmarks || frames_.epochs_.at(outgoing).visual==SensorHealth::Invalid) return true;
    std::set<BlockKey> priorKeys;
    if(graph.prior) priorKeys.insert(graph.prior->keys().begin(),graph.prior->keys().end());
    for(auto& item:store.landmarks_) {
        const auto original=item.second;
        if(!original.initialized || original.anchor.frameId!=outgoing.value()) continue;
        const BlockKey rho{BlockKind::Landmark,item.first.value()};
        const auto oldAnchor=store.find(original.anchor);
        const auto why=[&](const char* reason) { if(reasons) (*reasons)[item.first]=reason; };
        if(priorKeys.count(rho)) { why("historical_prior_coupled"); continue; }
        if(!oldAnchor || oldAnchor->bearingVelocity.norm()>1e-12) { why("missing_or_time_varying_anchor"); continue; }
        bool eligible=true;
        for(const auto& key:store.ofLandmark(item.first)) {
            const auto observation=store.find(key);
            if(observation->use==ObservationUse::Absorbed || observation->bearingVelocity.norm()>1e-12) eligible=false;
        }
        // An arbitrary non-visual cost may encode the old inverse-depth chart. Without
        // its explicit transport, changing rho would silently change that measurement.
        for(const auto& factor:graph.factors) if(std::find(factor.second.keys.begin(),factor.second.keys.end(),rho)!=factor.second.keys.end()
            && !store.byFactor_.count(factor.first)) eligible=false;
        if(!eligible) { why("absorbed_motion_or_external_factor"); continue; }
        Eigen::Vector3d point; kinematics::Transformation oldCamera;
        if(!pointWorld(graph,store,item.first,point,error)
            || !frames_.cameraPose(graph,outgoing,original.anchor.cameraIndex,oldCamera,error)) return false;
        const Eigen::Vector3d oldRay=(point-oldCamera.r()).normalized();
        std::optional<KeypointIdentifier> best;
        Eigen::Vector3d newBearing=Eigen::Vector3d::UnitZ(); double newRho=0;
        std::tuple<bool,double,uint64_t> bestScore{false,-1.0,0};
        for(const auto& key:store.ofLandmark(item.first)) {
            const auto observation=store.find(key); const StateId observer(key.frameId);
            if(observer==outgoing || observation->use!=ObservationUse::LiveFactor
                || frames_.epochs_.at(observer).visual==SensorHealth::Invalid) continue;
            kinematics::Transformation camera;
            if(!frames_.cameraPose(graph,observer,key.cameraIndex,camera,error)) return false;
            const Eigen::Vector3d ray=point-camera.r(); const double depth=ray.norm();
            if(depth<1e-6 || 1.0/depth<options_.minInverseDepth || 1.0/depth>options_.maxInverseDepth) continue;
            const auto& coordinate=graph.blocks.at(rho);
            if((coordinate.lower.size() && 1.0/depth<coordinate.lower[0])
                || (coordinate.upper.size() && 1.0/depth>coordinate.upper[0])) continue;
            const Eigen::Vector3d predicted=camera.C().transpose()*(ray/depth);
            const double angularError=std::atan2(predicted.cross(observation->bearing).norm(),predicted.dot(observation->bearing));
            const double parallax=std::atan2(oldRay.cross(ray/depth).norm(),oldRay.dot(ray/depth));
            if(angularError>options_.maxReanchorAngularError || parallax<options_.minReanchorParallax) continue;
            const auto score=std::make_tuple(frames_.epochs_.at(observer).keyframe,parallax,
                std::numeric_limits<uint64_t>::max()-key.frameId);
            if(!best || score>bestScore) { best=key; bestScore=score; newBearing=predicted; newRho=1.0/depth; }
        }
        if(!best) { why("no_safe_surviving_anchor"); continue; }
        WindowLandmark replacement=original; replacement.anchor=*best; replacement.anchorBearing=newBearing;
        const auto newAnchor=*store.find(*best);
        std::map<FactorId,FactorRecord> replacements;
        for(const auto& key:store.ofLandmark(item.first)) {
            const auto observation=store.find(key);
            if(observation->use!=ObservationUse::LiveFactor) continue;
            auto previous=graph.factors.find(observation->factorId);
            if(previous==graph.factors.end() || previous->second.lifecycle!=FactorLifecycle::Active) { eligible=false; break; }
            FactorRecord factor;
            if(!makeWindowVisualFactor(replacement,newAnchor,*observation,frames_,graph,options_,factor,error)) return false;
            factor.id=previous->first; factor.lifecycle=previous->second.lifecycle;
            factor.loss=previous->second.loss; factor.nisThreshold=previous->second.nisThreshold;
            Eigen::VectorXd before,after;
            if(!evaluate(previous->second,graph,rho,graph.blocks.at(rho).value[0],before)
                || !evaluate(factor,graph,rho,newRho,after) || (before-after).norm()>1e-6*(1.0+before.norm())) {
                eligible=false; break;
            }
            replacements.emplace(factor.id,std::move(factor));
        }
        if(!eligible) { why("candidate_residual_or_lifecycle_changed"); continue; }
        // The original anchor was implicit in the old chart. After moving the chart,
        // turn that image measurement into an explicit residual before removing its
        // pose, otherwise its bearing information would disappear from the Schur step.
        std::optional<FactorRecord> oldAnchorCost;
        if(oldAnchor->use==ObservationUse::TrackingOnly) {
            FactorRecord factor;
            if(!makeWindowVisualFactor(replacement,newAnchor,*oldAnchor,frames_,graph,options_,factor,error)) return false;
            Eigen::VectorXd residual;
            if(!evaluate(factor,graph,rho,newRho,residual) || residual.norm()>1e-6) { why("implicit_anchor_residual_changed"); continue; }
            if(!nextFactorId_) { error="factor ID exhausted during reanchor"; return false; }
            factor.id=nextFactorId_; factor.lifecycle=FactorLifecycle::Active; oldAnchorCost=std::move(factor);
        }
        BackendGraph proposed=graph;
        proposed.blocks.at(rho).owner=StateId(best->frameId); proposed.blocks.at(rho).value[0]=newRho;
        for(const auto& factor:replacements) proposed.factors.at(factor.first)=factor.second;
        if(oldAnchorCost) proposed.factors.emplace(oldAnchorCost->id,*oldAnchorCost);
        ReanchorInformationReport audit;
        if(!checkReanchorInformation(original,*oldAnchor,replacement,newAnchor,frames_,graph,proposed,options_,audit,error)) return false;
        if(!audit.equivalent) {
            why("information_mismatch");
            VLOG(1)<<"[Reanchor] rejected non-equivalent chart; landmark="<<item.first.value()
                <<" point_error="<<audit.pointError<<" tangent_error="<<audit.pointDerivativeError
                <<" information_error="<<audit.informationError<<" gradient_error="<<audit.gradientError;
            continue;
        }
        item.second=replacement;
        graph.blocks.at(rho).owner=StateId(best->frameId); graph.blocks.at(rho).value[0]=newRho;
        for(auto& factor:replacements) graph.factors.at(factor.first)=std::move(factor.second);
        if(oldAnchorCost) {
            ++nextFactorId_;
            const auto id=oldAnchorCost->id; graph.factors.emplace(id,std::move(*oldAnchorCost)); store.bind(original.anchor,id);
        }
        Eigen::Vector3d reconstructed;
        if(!pointWorld(graph,store,item.first,reconstructed,error) || (reconstructed-point).norm()>1e-7*(1.0+point.norm())) {
            error="reanchor changed world point"; return false;
        }
        changed.push_back(item.first);
    }
    return true;
}
} }
