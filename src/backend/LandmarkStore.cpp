/*
 * 中文阅读导引：LandmarkStore.cpp
 * 路标几何身份和观测索引的拥有式存储；优化 rho 唯一存放在 BackendGraph，避免第二份可写深度。
 * 按帧、路标、因子维护索引，consumed 记录已吸收入先验的观测身份；删除记录时仍须防止历史证据被再次当成新测量。
 * TrackingOnly 为关联/候选信息，LiveFactor 对应当前非线性残差，Absorbed 表示证据已进入历史先验；锚点可隐式参与残差而没有独立 factorId。
 */
#include "LandmarkStore.hpp"
#include "WindowJournal.hpp"
#include <Eigen/LU>
#include <cmath>
#include <algorithm>

namespace cgmli { namespace backend {
namespace {
const LandmarkStore::ObservationKeys emptyKeys;
void insertKey(LandmarkStore::ObservationKeys& keys,const KeypointIdentifier& key) {
    keys.insert(std::lower_bound(keys.begin(),keys.end(),key),key);
}
void eraseKey(LandmarkStore::ObservationKeys& keys,const KeypointIdentifier& key) {
    const auto it=std::lower_bound(keys.begin(),keys.end(),key);
    if(it!=keys.end() && *it==key) keys.erase(it);
}
}
LandmarkStore::ObservationKeys& LandmarkStore::writable(Bucket& bucket) {
    if(!bucket) bucket=std::make_shared<ObservationKeys>();
    else if(bucket.use_count()!=1) bucket=std::make_shared<ObservationKeys>(*bucket);
    return *bucket;
}
const WindowLandmark* LandmarkStore::find(LandmarkId id) const {
    auto it=landmarks_.find(id); return it==landmarks_.end()?nullptr:&it->second;
}
const WindowObservation* LandmarkStore::find(const KeypointIdentifier& key) const {
    auto it=observations_.find(key); return it==observations_.end()?nullptr:&it->second;
}
const LandmarkStore::ObservationKeys& LandmarkStore::inFrame(StateId id) const {
    auto it=byFrame_.find(id); return it==byFrame_.end()?emptyKeys:*it->second;
}
const LandmarkStore::ObservationKeys& LandmarkStore::ofLandmark(LandmarkId id) const {
    auto it=byLandmark_.find(id); return it==byLandmark_.end()?emptyKeys:*it->second;
}
const WindowObservation* LandmarkStore::inCamera(LandmarkId id,StateId frame,size_t camera) const {
    const auto& keys=ofLandmark(id);
    const auto it=std::lower_bound(keys.begin(),keys.end(),KeypointIdentifier(frame.value(),camera,0));
    return it!=keys.end() && it->frameId==frame.value() && it->cameraIndex==camera?find(*it):nullptr;
}
bool LandmarkStore::insert(WindowLandmark landmark,std::string& error) {
    if(!landmark.id.isInitialised() || landmark.id.value()<=largestId_ || !landmark.anchor.frameId
        || !landmark.anchorBearing.allFinite() || std::abs(landmark.anchorBearing.norm()-1.0)>1e-6
        || !std::isfinite(landmark.quality) || landmark.quality<0) {
        error="invalid landmark metadata or non-increasing/reused landmark ID"; return false;
    }
    largestId_=landmark.id.value(); landmarks_.emplace(landmark.id,std::move(landmark)); return true;
}
bool LandmarkStore::insert(WindowObservation observation,std::string& error) {
    if(!landmarks_.count(observation.landmark) || observations_.count(observation.key) || consumed(observation.key)
        || !observation.bearing.allFinite() || std::abs(observation.bearing.norm()-1.0)>1e-6
        || !observation.sqrtInformation.allFinite() || std::abs(observation.sqrtInformation.determinant())<1e-20
        || !observation.bearingVelocity.allFinite() || !std::isfinite(observation.referenceTimeOffset)
        || std::abs(observation.bearing.dot(observation.bearingVelocity))>1e-7*(1.0+observation.bearingVelocity.norm())) {
        error="invalid/duplicate observation or non-tangent bearing velocity"; return false;
    }
    // A point may appear in several cameras, but at most once per camera and epoch.
    if(inCamera(observation.landmark,StateId(observation.key.frameId),observation.key.cameraIndex)) {
        error="landmark already observed in this camera/epoch"; return false;
    }
    insertKey(writable(byFrame_[StateId(observation.key.frameId)]),observation.key);
    insertKey(writable(byLandmark_[observation.landmark]),observation.key);
    observations_.emplace(observation.key,std::move(observation)); return true;
}
void LandmarkStore::bind(const KeypointIdentifier& key,uint64_t factor) {
    auto& observation=observations_.at(key); observation.factorId=factor;
    observation.use=ObservationUse::LiveFactor; byFactor_[factor]=key;
}
void LandmarkStore::unbind(uint64_t id,WindowJournal* log) {
    const auto it=byFactor_.find(id);
    if(it==byFactor_.end()) return;
    if(log) WindowJournal::take(byFactor_,it,log->bindings);
    else byFactor_.erase(it);
}
void LandmarkStore::markConsumed(const KeypointIdentifier& key,WindowJournal* log) {
    if(log) log->consumed.push_back(key);
    if(!absorbedKeys_.insert(key).second && log) log->consumed.pop_back();
}
void LandmarkStore::eraseObservation(KeypointIdentifier key,WindowJournal* log) {
    auto it=observations_.find(key); if(it==observations_.end()) return;
    const auto removeIndex=[&](auto& table,auto id,auto member) {
        auto bucket=table.find(id);
        if(bucket==table.end()) return; // bulk removal already unlinked this side
        if(bucket->second->size()==1) {
            if(log) WindowJournal::take(table,bucket,log->*member);
            else table.erase(bucket);
        } else {
            auto& keys=writable(bucket->second);
            // Keep the vector alive via its table or the extracted node.
            // No new readers may pin the bucket until this transaction ends.
            if(log) log->indexEdits.push_back({&keys,key});
            eraseKey(keys,key);
        }
    };
    removeIndex(byFrame_,StateId(key.frameId),&WindowJournal::frames);
    removeIndex(byLandmark_,it->second.landmark,&WindowJournal::buckets);
    if(it->second.use==ObservationUse::LiveFactor) unbind(it->second.factorId,log);
    if(log) WindowJournal::take(observations_,it,log->removed);
    else observations_.erase(it);
}
void LandmarkStore::eraseLandmark(LandmarkId id,bool consumed,WindowJournal* log) {
    auto bucket=byLandmark_.find(id);
    if(bucket!=byLandmark_.end()) {
        auto keys=bucket->second;
        if(log) WindowJournal::take(byLandmark_,bucket,log->buckets);
        else byLandmark_.erase(bucket);
        for(const auto& key:*keys) {
            if(consumed) markConsumed(key,log);
            eraseObservation(key,log);
        }
    }
    if(log) WindowJournal::take(landmarks_,landmarks_.find(id),log->retired);
    else landmarks_.erase(id);
}
void LandmarkStore::eraseFrame(StateId id,WindowJournal* log) {
    auto bucket=byFrame_.find(id);
    if(bucket!=byFrame_.end()) {
        auto keys=bucket->second;
        if(log) WindowJournal::take(byFrame_,bucket,log->frames);
        else byFrame_.erase(bucket);
        for(const auto& key:*keys) eraseObservation(key,log);
    }
    auto it=absorbedKeys_.lower_bound(KeypointIdentifier(id.value(),0,0));
    while(it!=absorbedKeys_.end() && it->frameId==id.value()) {
        if(log) WindowJournal::take(absorbedKeys_,it++,log->expired);
        else it=absorbedKeys_.erase(it);
    }
}
void LandmarkStore::factorRemoved(uint64_t factor,bool absorbed,WindowJournal* log) {
    auto it=byFactor_.find(factor); if(it==byFactor_.end()) return;
    const auto key=it->second;
    auto& view=observations_.at(key);
    if(!absorbed && !(landmarks_.at(view.landmark).anchor==key)) {
        eraseObservation(key,log);
        return;
    }
    // A rejected reference ray may still be the anchor of a live range.
    if(log) log->edit(view);
    if(absorbed) {
        markConsumed(key,log);
        view.use=ObservationUse::Absorbed;
    } else {
        view.use=ObservationUse::TrackingOnly;
        view.factorId=0;
    }
    unbind(factor,log);
}

void WindowJournal::restore(BackendGraph& graph,LandmarkStore& store) {
    const auto putBack=[](auto& table,auto& saved) {
        for(auto& node:saved) if(!node.empty()) table.insert(std::move(node));
    };
    putBack(graph.factors,factors);
    if(firstNew) graph.factors.erase(graph.factors.lower_bound(firstNew),graph.factors.end());
    for(auto it=replacements.rbegin();it!=replacements.rend();++it)
        graph.factors.at(it->id)=std::move(*it);
    putBack(store.landmarks_,retired);
    putBack(store.observations_,removed);
    putBack(store.byFactor_,bindings);
    putBack(store.byFrame_,frames);
    putBack(store.byLandmark_,buckets);
    putBack(store.absorbedKeys_,expired);
    for(const auto& key:consumed) store.absorbedKeys_.erase(key);
    // Erase never shrinks capacity. Reverse insertion needs no allocation.
    for(auto it=indexEdits.rbegin();it!=indexEdits.rend();++it) insertKey(*it->bucket,it->key);
    for(auto it=views.rbegin();it!=views.rend();++it) {
        auto& obs=store.observations_.at(it->key);
        obs.use=it->use;
        obs.factorId=it->factor;
    }
    for(auto it=tracks.rbegin();it!=tracks.rend();++it) store.landmarks_.at(it->id)=*it;
}
bool LandmarkStore::valid(std::string& error) const {
    size_t frameCount=0,landmarkCount=0,liveCount=0;
    auto orderedObservation=observations_.begin();
    for(const auto& item:byFrame_) for(const auto& key:*item.second) {
        // KeypointIdentifier is ordered by frame/camera/key. The concatenated
        // frame index therefore admits one linear merge against the primary map.
        if(orderedObservation==observations_.end() || !(orderedObservation->first==key)
            || key.frameId!=item.first.value()) { error="invalid frame observation index"; return false; }
        ++orderedObservation; ++frameCount;
    }
    auto orderedLandmark=landmarks_.begin();
    for(const auto& item:byLandmark_) {
      const auto& keys=*item.second;
      if(keys.empty() || orderedLandmark==landmarks_.end() || orderedLandmark->first!=item.first) {
          error="observation has missing landmark or empty index"; return false;
      }
      ++orderedLandmark;
      for(size_t i=1;i<keys.size();++i) {
          const auto& a=keys[i-1]; const auto& b=keys[i];
          if(!(a<b) || (a.frameId==b.frameId && a.cameraIndex==b.cameraIndex)) {
              error="unordered/duplicate landmark camera index"; return false;
          }
      }
      for(const auto& key:keys) {
        auto obs=find(key); if(!obs || obs->landmark!=item.first) { error="invalid landmark observation index"; return false; } ++landmarkCount;
      }
    }
    if(orderedLandmark!=landmarks_.end()) { error="landmark has no observations"; return false; }
    for(const auto& item:observations_) {
        const auto& obs=item.second;
        if(!(obs.key==item.first)) { error="observation payload key differs from its table key"; return false; }
        // Both reverse indexes above already prove injective membership: a key
        // can match exactly one frame and exactly one landmark. Their checked
        // cardinalities below prove complete coverage, without four more tree
        // lookups per observation. Landmark existence was checked by the sorted
        // outer-index merge above, so there is no third lookup for every view.
        if(obs.use==ObservationUse::LiveFactor) {
            auto f=byFactor_.find(obs.factorId);
            if(!obs.factorId || f==byFactor_.end() || !(f->second==item.first)) { error="observation factor index mismatch"; return false; }
            ++liveCount;
        }
        if((obs.use==ObservationUse::TrackingOnly && obs.factorId)
            || (obs.use==ObservationUse::Absorbed && !consumed(item.first))
            || (obs.use==ObservationUse::LiveFactor && consumed(item.first))) {
            error="observation lifecycle/consumption mismatch"; return false;
        }
    }
    if(frameCount!=observations_.size() || landmarkCount!=observations_.size() || liveCount!=byFactor_.size()) {
        error="observation index cardinality mismatch"; return false;
    }
    return true;
}
} }
