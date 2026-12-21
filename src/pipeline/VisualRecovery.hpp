#pragma once

#include <backend/BackendTypes.hpp>
#include <ceres/cost_function.h>
#include <algorithm>
#include <array>
#include <cmath>

namespace cgmli::pipeline {

// At most ten distinct IDs are needed. The retry runs pre-NIS and cannot
// resurrect an observation rejected there. Check the raw whitened energy,
// never the smaller Huber cost, before starting a second solve.
inline bool visualSupport(const backend::BackendGraph& graph,StateId frame,bool preNis,size_t minimum=10) {
    std::array<uint64_t,10> ids{};
    if(!minimum || minimum>ids.size()) return false;
    size_t count=0;
    // Current observations are normally inserted last.
    for(auto it=graph.factors.rbegin();it!=graph.factors.rend();++it) {
        const auto& factor=it->second;
        if(factor.kind!=backend::FactorKind::Visual || factor.sensorEpoch!=frame || !factor.participates()) continue;
        const auto key=std::find_if(factor.keys.begin(),factor.keys.end(),
            [](auto k){return k.kind==backend::BlockKind::Landmark;});
        if(key==factor.keys.end() || std::find(ids.begin(),ids.begin()+count,key->id)!=ids.begin()+count) continue;
        if(preNis) {
            std::array<const double*,5> args{};
            // An unfamiliar factor layout must be judged by the normal gate.
            if(factor.keys.size()>args.size() || factor.cost->num_residuals()!=2) return true;
            for(size_t k=0;k<factor.keys.size();++k) args[k]=graph.blocks.at(factor.keys[k]).value.data();
            double r[2];
            if(!factor.cost->Evaluate(args.data(),r,nullptr)) return true;
            const double energy=r[0]*r[0]+r[1]*r[1];
            if(!std::isfinite(energy) || energy>factor.nisThreshold) continue;
        }
        ids[count++]=key->id;
        if(count==minimum) return true;
    }
    return false;
}

inline bool completeImuEdge(const backend::BackendGraph& graph,StateId from,StateId to,Time begin,Time end) {
    using backend::BlockKey;
    for(auto it=graph.factors.rbegin();it!=graph.factors.rend();++it) {
        const auto& f=it->second;
        if(f.kind!=backend::FactorKind::Imu || !f.participates() || f.keys.size()<4 ||
            !(f.keys[0]==BlockKey::pose(from) && f.keys[1]==BlockKey::speedBias(from) &&
              f.keys[2]==BlockKey::pose(to) && f.keys[3]==BlockKey::speedBias(to))) continue;
        const auto& r=f.imuReplay;
        if(r && r->completeSamples && r->parameters && r->start==begin && r->end==end &&
            begin<end && r->samples.size()>=2 && r->samples.front().timeStamp<=begin &&
            r->samples.back().timeStamp>=end) return true;
    }
    return false;
}

} // namespace cgmli::pipeline
