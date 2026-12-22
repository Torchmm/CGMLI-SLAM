/*
 * 中文阅读导引：LandmarkStore.hpp
 * 路标几何身份和观测索引的拥有式存储；优化 rho 唯一存放在 BackendGraph，避免第二份可写深度。
 * 按帧、路标、因子维护索引，consumed 记录已吸收入先验的观测身份；删除记录时仍须防止历史证据被再次当成新测量。
 * TrackingOnly 为关联/候选信息，LiveFactor 对应当前非线性残差，Absorbed 表示证据已进入历史先验；锚点可隐式参与残差而没有独立 factorId。
 */
#pragma once
#include "WindowDataTypes.hpp"
#include "WindowTable.hpp"
#include <map>
#include <memory>
#include <set>
#include <string>

namespace cgmli { namespace backend {
class SlidingWindowManager;
struct WindowJournal;

/// Authoritative geometric identities and observation table. No optimized coordinate
/// values are duplicated here; graph rho and live camera poses produce world estimates.
class LandmarkStore {
public:
    /// Sorted unique keys. Small per-track vectors keep window checkpoints contiguous
    /// instead of allocating a red-black-tree node for every reverse-index entry.
    using ObservationKeys=std::vector<KeypointIdentifier>;
    const WindowTable<LandmarkId,WindowLandmark>& landmarks() const { return landmarks_; }
    const WindowTable<KeypointIdentifier,WindowObservation>& observations() const { return observations_; }
    const WindowLandmark* find(LandmarkId id) const;
    const WindowObservation* find(const KeypointIdentifier& key) const;
    const ObservationKeys& inFrame(StateId frame) const;
    const ObservationKeys& ofLandmark(LandmarkId id) const;
    const WindowObservation* inCamera(LandmarkId id,StateId frame,size_t camera) const;
    size_t size() const { return landmarks_.size(); }
    bool consumed(const KeypointIdentifier& key) const { return absorbedKeys_.count(key)!=0; }
    bool valid(std::string& error) const;
private:
    friend class SlidingWindowManager;
    friend struct WindowJournal;
    friend class FixedLagBackend;
    bool insert(WindowLandmark landmark,std::string& error);
    bool insert(WindowObservation observation,std::string& error);
    void eraseObservation(KeypointIdentifier key,WindowJournal* log=nullptr);
    void eraseLandmark(LandmarkId id,bool consumed=false,WindowJournal* log=nullptr);
    void eraseFrame(StateId id,WindowJournal* log=nullptr);
    void bind(const KeypointIdentifier& key,uint64_t factorId);
    void factorRemoved(uint64_t factorId,bool absorbed,WindowJournal* log=nullptr);
    void unbind(uint64_t factorId,WindowJournal* log);
    void markConsumed(const KeypointIdentifier& key,WindowJournal* log);
    WindowTable<LandmarkId,WindowLandmark> landmarks_;
    WindowTable<KeypointIdentifier,WindowObservation> observations_;
    // Immutable to readers. A checkpoint shares the sorted key arrays;
    // writes detach just the two affected buckets, never the entire index.
    using Bucket=std::shared_ptr<ObservationKeys>;
    static ObservationKeys& writable(Bucket& bucket);
    std::map<StateId,Bucket> byFrame_;
    WindowTable<LandmarkId,Bucket> byLandmark_;
    WindowTable<uint64_t,KeypointIdentifier> byFactor_;
    // Tombstones are scoped to active frames, not an unbounded history. They prevent
    // an erased historical observation from being recycled into another independent cost.
    std::set<KeypointIdentifier> absorbedKeys_;
    uint64_t largestId_=0;
};
} }
