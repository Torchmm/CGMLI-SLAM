#pragma once

#include "BackendProblem.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace cgmli::backend::detail {

// A conditional update has two live epochs. Only the newest 15 columns
// can still be free on the next update. Keep one bounded contribution per
// modality and never retain pointers into a Ceres problem.
struct MotionHistory {
    struct Record {
        FactorId id;
        std::shared_ptr<const ::ceres::CostFunction> cost;
        std::shared_ptr<const ::ceres::LossFunction> loss;
        std::vector<BlockKey> keys;
    };
    struct Group {
        std::vector<Record> records;
        std::map<BlockKey,Eigen::VectorXd> anchors;
        Eigen::MatrixXd J,H;
        Eigen::VectorXd r;
    };
    StateId epoch;
    std::array<Group,3> groups;
};

struct MotionStats {
    int historyRows=0,factorizations=0,backsolves=0;
    std::array<int,3> carried{};
};

// Check displacement against the actual linearization point, never the
// preceding iterate. Non-state blocks (including inverse range and rig) are exact.
inline bool sameMotionChart(const ParameterBlock& p,const Eigen::VectorXd& x) {
    if(x.size()!=p.value.size()) return false;
    if(!p.key.isState()) return p.value==x;
    if(p.key.kind==BlockKind::Pose)
        return (p.value.head<3>()-x.head<3>()).squaredNorm()<=4e-6 &&
            (p.value.tail<4>()-x.tail<4>()).squaredNorm()<=2.5e-7;
    return (p.value.head<3>()-x.head<3>()).squaredNorm()<=1e-4 &&
        (p.value.tail<6>()-x.tail<6>()).squaredNorm()<=1e-6;
}

inline bool solveMotion(BackendGraph& graph,SolveWorkspace& ws,StateId newest,
    std::shared_ptr<const MotionHistory>& history,int budget,int minimum,int threads,double seconds,
    ::ceres::Solver::Summary& result,MotionStats& stats) {
    using Clock=std::chrono::steady_clock;
    const auto start=Clock::now();
    const auto elapsed=[](auto t){return std::chrono::duration<double>(Clock::now()-t).count();};
    auto& problem=*ws.problem;
    if(!newest.isInitialised() || budget<1 || ws.residuals.empty()) return false;
    StateId previous;
    for(auto key:ws.used) {
        const auto& p=graph.blocks.at(key);
        if(p.constant) continue;
        if(!key.isState() || p.lower.size() || p.upper.size() ||
            problem.ParameterBlockTangentSize(p.value.data())!=p.tangentSize()) return false;
        if(key.id==newest.value()) continue;
        if(previous.isInitialised() && previous.value()!=key.id) return false;
        previous=StateId(key.id);
    }
    if(!previous.isInitialised()) return false;
    ::ceres::Problem::EvaluateOptions all;
    all.num_threads=threads;
    std::array<ParameterBlock*,4> blocks{};
    std::array<Eigen::VectorXd,4> base,anchor;
    int index=0;
    for(auto id:{previous,newest}) for(auto key:{BlockKey::pose(id),BlockKey::speedBias(id)}) {
        if(!ws.used.count(key)) return false;
        auto& p=graph.blocks.at(key);
        if(p.constant || p.tangentSize()!=(index%2?9:6)) return false;
        blocks[index]=&p;
        base[index++]=p.value;
        all.parameter_blocks.push_back(p.value.data());
    }
    struct Restore {
        std::array<ParameterBlock*,4>& blocks;
        const std::array<Eigen::VectorXd,4>& values;
        bool keep=false;
        ~Restore() { if(!keep) for(int i=0;i<4;++i) blocks[i]->value=values[i]; }
    } restore{blocks,base};

    using Group=MotionHistory::Group;
    std::array<const Group*,3> reuse{};
    std::array<Group,3> subset;
    std::set<FactorId> carried;
    if(history && history->epoch==previous) {
        for(int m=0;m<3;++m) {
            const auto& group=history->groups[m];
            if(group.records.empty()) continue;
            // A few tracks commonly disappear at retirement or refit. Remove
            // just their J'J contributions, retaining every unchanged row.
            auto& kept=subset[m];
            std::vector<int> missing;
            int offset=0;
            for(const auto& record:group.records) {
                bool valid=ws.residuals.count(record.id)>0;
                if(valid) {
                    const auto& f=graph.factors.at(record.id);
                    valid=f.participates() && f.cost==record.cost && f.loss==record.loss && f.keys==record.keys;
                }
                if(valid) for(auto key:record.keys) {
                    const auto& p=graph.blocks.at(key);
                    if((!p.constant && key.id!=previous.value()) || !sameMotionChart(p,group.anchors.at(key))) {
                        valid=false; break;
                    }
                }
                const int n=record.cost->num_residuals();
                if(!valid) for(int row=0;row<n;++row) missing.push_back(offset+row);
                offset+=n;
            }
            if(missing.empty()) reuse[m]=&group;
            else if(missing.size()*2<size_t(offset)) {
                kept.H=group.H;
                kept.J.resize(offset-missing.size(),15);
                kept.r.resize(kept.J.rows());
                size_t skip=0;
                int row=0;
                for(const auto& record:group.records) {
                    const int n=record.cost->num_residuals();
                    if(skip<missing.size() && missing[skip]==row) {
                        kept.H.noalias()-=group.J.middleRows(row,n).transpose()*group.J.middleRows(row,n);
                        skip+=n;
                    } else {
                        kept.records.push_back(record);
                        kept.J.middleRows(row-skip,n)=group.J.middleRows(row,n);
                        kept.r.segment(row-skip,n)=group.r.segment(row,n);
                    }
                    row+=n;
                }
                reuse[m]=&kept;
            }
            if(reuse[m]) for(const auto& record:reuse[m]->records) carried.insert(record.id);
        }
    }
    auto fresh=all,old=all;
    auto next=std::make_shared<MotionHistory>();
    next->epoch=newest;
    std::array<std::vector<int>,3> outgoing;
    int rows=0;
    for(const auto& entry:ws.residuals) {
        if(carried.count(entry.first)) continue;
        const auto& f=graph.factors.at(entry.first);
        fresh.residual_blocks.push_back(entry.second);
        const int m=f.kind==FactorKind::Visual?0:f.kind==FactorKind::Imu?1:f.kind==FactorKind::Lidar?2:-1;
        if(m>=0 && std::any_of(f.keys.begin(),f.keys.end(),[&](BlockKey k){return k.isState() && k.id==newest.value();})) {
            auto& group=next->groups[m];
            group.records.push_back({entry.first,f.cost,f.loss,f.keys});
            for(auto key:f.keys) group.anchors.try_emplace(key);
            for(int j=0;j<f.cost->num_residuals();++j) outgoing[m].push_back(rows+j);
        }
        rows+=f.cost->num_residuals();
    }
    if(ws.priorResidual) {
        fresh.residual_blocks.push_back(ws.priorResidual);
        rows+=graph.prior->num_residuals();
    }
    if(fresh.residual_blocks.empty()) return false;
    for(auto group:reuse) if(group)
        for(const auto& entry:group->records) old.residual_blocks.push_back(ws.residuals.at(entry.id));
    all.residual_blocks=fresh.residual_blocks;
    all.residual_blocks.insert(all.residual_blocks.end(),old.residual_blocks.begin(),old.residual_blocks.end());
    ::ceres::Solver::Summary summary;
    summary.num_jacobian_evaluations=summary.num_residual_evaluations=0;
    summary.jacobian_evaluation_time_in_seconds=summary.residual_evaluation_time_in_seconds=0;
    summary.linear_solver_time_in_seconds=0;
    Eigen::MatrixXd J(problem.NumResiduals(),30),H(30,30);
    Eigen::VectorXd r(J.rows()),linearResidual;
    // Diagonal scaling makes LM damping a scalar shift. A new trust
    // radius only changes 30 denominators, never the eigenspace.
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> factor;
    Eigen::MatrixXd basis;
    Eigen::VectorXd eigenvalues;
    // The conditional window has a fixed history and no gauge freedom
    // when fully observed. Start with the Gauss-Newton solution in its
    // numerical range. If rank is lost or descent fails, use Ceres LM.
    double lambda=0.;
    std::vector<double> residuals;
    ::ceres::CRSMatrix sparse;
    bool rebuild=true,converged=false;
    double cost=0;
    int accepted=0;
    for(int i=0;i<budget;++i) {
        if(i && i>=minimum && elapsed(start)>=seconds) break;
        if(rebuild) {
            const auto begin=Clock::now();
            bool useHistory=i==0 && !old.residual_blocks.empty();
            double oldCost=0;
            if(useHistory) {
                if(!problem.Evaluate(old,&oldCost,&residuals,nullptr,nullptr) ||
                    int(residuals.size())!=J.rows()-rows) return false;
                r.tail(residuals.size())=Eigen::Map<const Eigen::VectorXd>(residuals.data(),residuals.size());
                int offset=rows;
                for(auto group:reuse) if(group) {
                    // Reject stale whitening (e.g. a changed Huber regime).
                    const auto diff=r.segment(offset,group->r.size())-group->r;
                    if(diff.cwiseAbs().maxCoeff()>.25) useHistory=false;
                    offset+=int(group->J.rows());
                }
            }
            if(!problem.Evaluate(useHistory?fresh:all,&cost,&residuals,nullptr,&sparse) ||
               sparse.num_cols!=30 || sparse.num_rows!=(useHistory?rows:J.rows())) return false;
            J.setZero();
            for(int j=0;j<sparse.num_rows;++j)
                for(int k=sparse.rows[j];k<sparse.rows[j+1];++k) J(j,sparse.cols[k])=sparse.values[k];
            r.head(sparse.num_rows)=Eigen::Map<const Eigen::VectorXd>(residuals.data(),residuals.size());
            H.noalias()=J.topRows(sparse.num_rows).transpose()*J.topRows(sparse.num_rows);
            if(useHistory) {
                cost+=oldCost;
                int offset=rows;
                for(int m=0;m<3;++m) if(auto group=reuse[m]) {
                    J.block(offset,0,group->J.rows(),15)=group->J;
                    H.topLeftCorner(15,15)+=group->H;
                    stats.carried[m]=int(group->J.rows());
                    offset+=stats.carried[m];
                }
                stats.historyRows=offset-rows;
            }
            if(!H.allFinite() || !r.allFinite() || !std::isfinite(cost)) return false;
            if(!i) summary.initial_cost=cost;
            for(int k=0;k<4;++k) anchor[k]=blocks[k]->value;
            linearResidual=r;
            ++summary.num_jacobian_evaluations;
            summary.jacobian_evaluation_time_in_seconds+=elapsed(begin);
            const auto factorStart=Clock::now();
            const Eigen::VectorXd scale=H.diagonal().array().max(1e-6).rsqrt();
            factor.compute(scale.asDiagonal()*H*scale.asDiagonal());
            if(factor.info()!=Eigen::Success || factor.eigenvalues().minCoeff()<-1e-9) return false;
            eigenvalues=factor.eigenvalues();
            const double floor=30.*std::numeric_limits<double>::epsilon()*eigenvalues.maxCoeff();
            if(!(eigenvalues.minCoeff()>floor)) return false;
            basis=scale.asDiagonal()*factor.eigenvectors();
            ++stats.factorizations;
            summary.linear_solver_time_in_seconds+=elapsed(factorStart);
        }
        const auto solveStart=Clock::now();
        const Eigen::VectorXd g=J.transpose()*r;
        const Eigen::VectorXd step=-basis*((basis.transpose()*g).array()/(eigenvalues.array()+lambda)).matrix();
        ++stats.backsolves;
        summary.linear_solver_time_in_seconds+=elapsed(solveStart);
        if(!step.allFinite()) return false;
        if(step.lpNorm<Eigen::Infinity>()<1e-10) { converged=true; break; }
        const double predicted=-step.dot(g+.5*(H*step));
        if(!(predicted>0)) return false;
        const auto trialStart=Clock::now();
        int offset=0;
        bool close=true;
        for(int k=0;k<4;++k) {
            auto& p=*blocks[k];
            if(p.manifold) {
                Eigen::Matrix<double,7,1> value;
                if(!p.manifold->Plus(p.value.data(),step.data()+offset,value.data())) return false;
                p.value=value;
            } else p.value+=step.segment(offset,p.tangentSize());
            offset+=p.tangentSize();
            close=close && sameMotionChart(p,anchor[k]);
        }
        double trial=0;
        if(!problem.Evaluate(all,&trial,&residuals,nullptr,nullptr) || !std::isfinite(trial) ||
            residuals.size()!=size_t(J.rows())) return false;
        ++summary.num_residual_evaluations;
        summary.residual_evaluation_time_in_seconds+=elapsed(trialStart);
        const double gain=(cost-trial)/predicted;
        if(!(gain>1e-3)) return false; // Restore entry values and use ordinary Ceres.
        ++accepted;
        auto& iteration=summary.iterations.emplace_back();
        iteration.iteration=i+1;
        iteration.step_is_successful=true;
        converged=cost-trial<=1e-6*cost;
        cost=trial;
        if(converged) break;
        // Base regularization on the observed model discrepancy, in
        // units of the weakest retained curvature.
        lambda=eigenvalues.minCoeff()*std::min(1.,std::abs(1.-gain));
        const Eigen::Map<const Eigen::VectorXd> nextResidual(residuals.data(),residuals.size());
        // A large improvement in a linear IMU residual is not evidence
        // of changed curvature. Check the *prediction error* instead.
        rebuild=!close || std::abs(1.-gain)>.1 || (i==0 && stats.historyRows>0) ||
            (nextResidual-r-J*step).cwiseAbs().maxCoeff()>.25;
        r=nextResidual;
    }
    if(!accepted && !converged) return false;
    for(int m=0;m<3;++m) {
        auto& group=next->groups[m];
        if(group.records.empty()) continue;
        for(auto& ref:group.anchors) {
            ref.second=graph.blocks.at(ref.first).value;
            for(int k=0;k<4;++k) if(blocks[k]->key==ref.first) ref.second=anchor[k];
        }
        group.J.resize(outgoing[m].size(),15);
        group.r.resize(outgoing[m].size());
        int index=0;
        for(int row:outgoing[m]) {
            group.J.row(index)=J.row(row).tail(15);
            group.r[index++]=linearResidual[row];
        }
        group.H.noalias()=group.J.transpose()*group.J;
    }
    summary.final_cost=cost;
    summary.num_parameter_blocks=problem.NumParameterBlocks();
    summary.num_residual_blocks=problem.NumResidualBlocks();
    summary.num_residuals=problem.NumResiduals();
    summary.num_effective_parameters=summary.num_effective_parameters_reduced=30;
    summary.linear_solver_type_used=::ceres::DENSE_NORMAL_CHOLESKY;
    summary.num_successful_steps=accepted;
    summary.num_unsuccessful_steps=0;
    summary.termination_type=converged?::ceres::CONVERGENCE : ::ceres::NO_CONVERGENCE;
    summary.message="Incremental conditional LVIO";
    result=std::move(summary);
    restore.keep=true;
    history=std::move(next);
    return true;
}
}
