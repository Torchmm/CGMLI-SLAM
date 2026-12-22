#pragma once
#include "BackendTypes.hpp"
#include <iterator>
#include <vector>
#include "LandmarkStore.hpp"

namespace cgmli { namespace backend {

// Private to one checkpointed step. Never copied into a window or a snapshot.
// Only native eviction may use this journal: it removes observations, can
// replace a chart, and only inserts factors with fresh, monotone ids.
struct WindowJournal {
    using Factors=decltype(BackendGraph::factors);
    using Key=KeypointIdentifier;
    struct ViewEdit { Key key; LandmarkId landmark; ObservationUse use; FactorId factor; };
    struct IndexEdit { LandmarkStore::ObservationKeys* bucket; Key key; };
    FactorId firstNew=0;
    bool audit=false;
    std::vector<Factors::node_type> factors;
    std::vector<FactorRecord> replacements;
    std::vector<WindowLandmark> tracks;
    std::vector<ViewEdit> views;
    std::vector<IndexEdit> indexEdits;
    std::vector<decltype(LandmarkStore::landmarks_)::node_type> retired;
    std::vector<decltype(LandmarkStore::observations_)::node_type> removed;
    std::vector<decltype(LandmarkStore::byFrame_)::node_type> frames;
    std::vector<decltype(LandmarkStore::byLandmark_)::node_type> buckets;
    std::vector<decltype(LandmarkStore::byFactor_)::node_type> bindings;
    std::vector<decltype(LandmarkStore::absorbedKeys_)::node_type> expired;
    std::vector<Key> consumed;

    // Reserve a log slot before unlinking a node, including on allocation failure.
    template<class Table,class It,class List>
    static void take(Table& table,It it,List& saved) {
        saved.emplace_back();
        saved.back()=table.extract(it);
    }
    static Factors::iterator erase(Factors& table,Factors::iterator it,WindowJournal* log) {
        if(!log) return table.erase(it);
        auto next=std::next(it);
        take(table,it,log->factors);
        return next;
    }
    static void erase(Factors& table,FactorId id,WindowJournal* log) {
        const auto it=table.find(id);
        if(it!=table.end()) erase(table,it,log);
    }
    void edit(const WindowObservation& v) {
        views.push_back({v.key,v.landmark,v.use,v.factorId});
    }
    void restore(BackendGraph& graph,LandmarkStore& store);
};

} }
