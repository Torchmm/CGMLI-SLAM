/*
 * 中文阅读导引：BackendOptimizer.cpp
 * 固定窗口非线性求解器：从 BackendGraph 的逻辑键建立临时 Ceres 借用视图，执行统计剔除、求解、验收和回滚。
 * 位姿块为 [p_WB,q_xyzw]，真正的局部增量由 LeftSE3Manifold 定义；速度偏置为 [v_W,bg_S,ba_S]。
 * NIS 在鲁棒核之前计算，删除超限因子后允许有限次 refit；所有轮次共享迭代和求解时间预算。
 * 默认 0.04 秒是后端求解调用预算，不包括装图、统计门控、边缘化和应用回调，也不限制前端局部 refine 的独立预算。
 */
#include "BackendOptimizer.hpp"
#include <common/TaskPool.hpp>
#include "BackendProblem.hpp"
#include "IncrementalMotion.hpp"
#include "VisualBatchAudit.hpp"
#include "GpuRetainedPacking.hpp"
#include "VisualSphereBatchMath.hpp"
#ifdef CGMLI_ENABLE_CUDA_ORB
#include <lidar/PointPlaneNormals.hpp>
#include <lidar/LocalMap.hpp>
#endif
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SparseCore>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <future>
#include <glog/logging.h>
#include <thread>

namespace cgmli {
    namespace backend {
#ifdef CGMLI_ENABLE_CUDA_ORB
        namespace {
            struct OnlineSchurTiming {
                double cpuNormalMs=0,gpuLaunchMs=0,gpuStepWaitMs=0,gpuTrialMs=0,cpuTrialMs=0;
                size_t gpuImu=0,gpuPriors=0,cpuFactors=0,directPlanes=0,reusedPlanes=0,rebuiltPlanes=0,historyHits=0;
                bool resident=false,hostCholesky=false;
                int statusWaits=0,pairedSteps=0,linearizations=0,gradientUpdates=0,refreshRejected=0,hostDownloads=0,factorReuse=0,factorBuilds=0;
            };
            // Only scalar landmarks that appear exclusively in supported visual
            // factors can be eliminated independently. Supported retained
            // factors share the same device iteration as the visual factors.
            // 在线 GPU Schur 只接受可独立消去的标量路标；不支持的 retained 因子可在主机线性化并汇合。
            // 候选步有独立原值备份，退出前未标记接受则恢复；几何、损失与正规方程一致性检查失败交由上层回退。
            bool solveVisualSchur(BackendGraph& graph,detail::SolveWorkspace& workspace,double huberScale,
                int maxIterations,int minIterations,int threads,double seconds,bool scoped,
                lidar::detail::PointPlaneNormals::Snapshot& planeHistory,
                ::ceres::Solver::Summary& result,OnlineSchurTiming& timing,std::string& reason) {
                auto& problem=*workspace.problem;
                auto& cache=workspace.visualCache;
                if((!workspace.schur && !scoped) || !cache.batchFactors()) { reason="no independent visual Schur partition"; return false; }
                struct Variable {
                    ParameterBlock* block;
                    const ::ceres::Manifold* manifold;
                    int column,width,offset,lift;
                };
                std::map<BlockKey,Variable> variables;
                std::vector<BlockKey> pointKeys;
                std::vector<double> lifts;
                int retained=0,dimension=0,ambient=0;
                ::ceres::Problem::EvaluateOptions cpuOptions;
                const auto evaluateHost=[&](double* cost,std::vector<double>* residuals,::ceres::CRSMatrix* jacobian) {
                    ComputeBudget cpu(threads);
                    cpuOptions.num_threads=cpu.threads();
                    return problem.Evaluate(cpuOptions,cost,residuals,nullptr,jacobian);
                };
                const auto bind=[&](BlockKey key,bool point) {
                    auto& block=graph.blocks.at(key);
                    const auto* manifold=problem.GetManifold(block.value.data());
                    const int size=int(block.value.size()),width=problem.ParameterBlockTangentSize(block.value.data());
                    if(width<=0 || (point && (size!=1 || manifold)) ||
                        ((block.lower.size() || block.upper.size()) && (size!=1 || manifold))) return false;
                    variables.emplace(key,Variable{&block,manifold,dimension,width,ambient,int(lifts.size())});
                    lifts.resize(lifts.size()+size*width,0);
                    dimension+=width;
                    ambient+=size;
                    return true;
                };
                for(auto key:workspace.used) {
                    auto& block=graph.blocks.at(key);
                    if(block.constant) continue;
                    if(key.kind==BlockKind::Landmark) pointKeys.push_back(key);
                    else {
                        if(!bind(key,false)) { reason="unsupported retained manifold bounds"; return false; }
                        cpuOptions.parameter_blocks.push_back(block.value.data());
                    }
                }
                retained=dimension;
                for(auto key:pointKeys) if(!bind(key,true)) { reason="non-scalar landmark"; return false; }
                if(retained<=0 || (!scoped && pointKeys.empty()) || retained>512 || dimension>4000) {
                    reason="unsupported Schur dimensions"; return false;
                }
                const auto retainsOnly=[&](const auto& keys) {
                    for(auto key:keys) if(key.kind==BlockKind::Landmark && variables.count(key)) return false;
                    return true;
                };
                detail::GpuRetainedFactors retainedFactors;
                const auto packBlock=[&](BlockKey key,detail::GpuRetainedBlock& out) {
                    const auto& b=graph.blocks.at(key);
                    const auto v=variables.find(key);
                    out.size=int(b.value.size());
                    if(b.manifold) {
                        if(!dynamic_cast<const LeftSE3Manifold*>(b.manifold.get()) || out.size!=7) return false;
                        out.chart=detail::GpuChart::LeftSE3;
                    } else if(out.size>9) return false;
                    if(v!=variables.end()) {
                        out.width=v->second.width; out.column=v->second.column;
                        if(out.chart==detail::GpuChart::LeftSE3 && out.width==3 &&
                            dynamic_cast<const detail::SolveWorkspace::RigRotationManifold*>(v->second.manifold))
                            out.chart=detail::GpuChart::RotationOnly;
                        else if(out.chart==detail::GpuChart::LeftSE3 && out.width!=6) return false;
                        if(out.chart==detail::GpuChart::Euclidean && v->second.manifold &&
                            (key.kind!=BlockKind::SpeedBias || out.width!=3 ||
                             !dynamic_cast<const ::ceres::SubsetManifold*>(v->second.manifold))) return false;
                    }
                    out.offset=cache.bindSchurParameter(b.value.data(),out.size);
                    return true;
                };
                if(workspace.priorResidual) {
                    if(!retainsOnly(graph.prior->keys())) { reason="prior contains a free landmark"; return false; }
                    if(!detail::packGpuPrior(*graph.prior,packBlock,retainedFactors)) cpuOptions.residual_blocks.push_back(workspace.priorResidual);
                }
                std::vector<detail::DirectVisualLayout> layout;
                layout.reserve(cache.batchFactors());
                int deferredRows=0;
                lidar::detail::PointPlaneNormals planes;
                if(!scoped) planes.startIncremental(planeHistory);
                const auto planeBlock=[&](BlockKey key) -> lidar::detail::PointPlaneNormals::Block {
                    auto it=variables.find(key);
                    if(it==variables.end()) return {}; // Constant blocks stay on Ceres.
                    const auto& v=it->second;
                    return {v.block->value.data(),v.column,v.width,v.manifold};
                };
                for(const auto& entry:workspace.residuals) {
                    const auto& f=graph.factors.at(entry.first);
                    if(f.kind!=FactorKind::Visual) {
                        if(!retainsOnly(f.keys)) { reason="nonvisual factor contains a free landmark"; return false; }
                        if(f.kind==FactorKind::Lidar && f.keys.size()==2 &&
                            planes.add(f,planeBlock(f.keys[0]),planeBlock(f.keys[1]))) continue;
                        if(!detail::packGpuRetainedFactor(f,true,packBlock,retainedFactors)) cpuOptions.residual_blocks.push_back(entry.second);
                        continue;
                    }
                    if(!entry.second) ++deferredRows;
                    if(f.keys.size()>5) { reason="unsupported visual parameter layout"; return false; }
                    detail::DirectVisualLayout row;
                    if(!detail::packGpuVisualLoss(f,true,huberScale,row)) {
                        reason="unsupported visual loss"; return false;
                    }
                    for(size_t b=0;b<f.keys.size();++b) {
                        const auto variable=variables.find(f.keys[b]);
                        if(variable==variables.end()) continue;
                        const auto& v=variable->second;
                        row.column[b]=v.column; row.width[b]=v.width; row.plus[b]=v.lift;
                    }
                    layout.push_back(row);
                }
                if(layout.size()!=cache.batchFactors()) { reason="visual factor outside CUDA batch"; return false; }
                timing.gpuImu=retainedFactors.imu.size(); timing.gpuPriors=retainedFactors.priors.size();
                timing.directPlanes=planes.size();
                const auto cameraTime=variables.find({BlockKind::CameraTimeOffset,0});
                const bool canRefresh=timing.directPlanes && timing.gpuImu && timing.gpuPriors &&
                    !scoped && cpuOptions.residual_blocks.empty() && !pointKeys.empty() &&
                    std::none_of(variables.begin(),variables.end(),[](const auto& v){
                        return v.first.isCalibration() && v.first.kind!=BlockKind::CameraTimeOffset;
                    });
                std::vector<detail::GpuVariable> gpuVariables;
                if(cpuOptions.residual_blocks.empty() && (!planes.size() || canRefresh)) for(const auto& entry:variables) {
                    detail::GpuVariable v;
                    if(!packBlock(entry.first,v.state)) { gpuVariables.clear(); break; }
                    v.lift=entry.second.lift;
                    gpuVariables.push_back(v);
                }
                if(planes.size() && !gpuVariables.empty()) {
                    retainedFactors.planes.reserve(planes.size());
                    const bool packed=planes.visitGroups([&](const auto& rows) {
                        const auto& keys=rows.front().factor->keys;
                        detail::GpuRetainedBlock pose,speed;
                        if(!packBlock(keys[0],pose) || !packBlock(keys[1],speed)) return false;
                        for(size_t i=0;i<rows.size();++i) {
                            if(i%32==0) retainedFactors.tiles.push_back({pose.offset,speed.offset,pose.column,
                                speed.column,int(retainedFactors.planes.size()),int(std::min<size_t>(32,rows.size()-i))});
                            const auto& m=*rows[i].match;
                            detail::GpuPlane p{};
                            Eigen::Map<Eigen::Vector3d> n(p.normal),point(p.point);
                            n=m.invSigma*m.normal;
                            point=m.pointInBody-m.biasJacobian*m.referenceBias;
                            p.dt=m.dt;
                            p.constant=-n.dot(m.center+(.5*m.gravity*m.dt*m.dt)*m.gravityDirection);
                            Eigen::Map<Eigen::Matrix<double,3,6>> bias(p.bias);
                            bias=m.biasJacobian;
                            if(rows[i].loss) {
                                // PointPlaneNormals accepts only exact Huber losses.
                                // Outside the quadratic region rho'(s)=delta/sqrt(s).
                                double rho[3];
                                rows[i].loss->Evaluate(0x1p40,rho);
                                p.huber=0x1p20*rho[1];
                                if(!(rho[1]>0 && rho[1]<1)) return false;
                            }
                            retainedFactors.planes.push_back(p);
                        }
                        return true;
                    });
                    if(!packed) {
                        retainedFactors.planes.clear(); retainedFactors.tiles.clear();
                        gpuVariables.clear();
                    } else if(cameraTime!=variables.end()) retainedFactors.clockColumn=cameraTime->second.column;
                }
                timing.resident=!gpuVariables.empty();
                timing.cpuFactors=cpuOptions.residual_blocks.size()+(timing.resident?0:timing.directPlanes);

                struct TrialState {
                    VisualEvaluationCache& cache;
                    const std::map<BlockKey,Variable>& variables;
                    std::vector<double> original;
                    bool keep=false;
                    void write(const std::vector<double>& values) const {
                        for(const auto& entry:variables) {
                            const auto& v=entry.second;
                            std::copy_n(values.data()+v.offset,v.block->value.size(),v.block->value.data());
                        }
                    }
                    ~TrialState() { if(!keep) write(original); cache.setBatchMode(VisualBatchMode::Schur); }
                } trial{cache,variables,std::vector<double>(ambient)};
                for(const auto& entry:variables) {
                    const auto& v=entry.second;
                    std::copy_n(v.block->value.data(),v.block->value.size(),trial.original.data()+v.offset);
                }
                auto accepted=trial.original;
                std::vector<double> candidate(ambient),lower(dimension),upper(dimension);
                const auto lowerBound=[](const ParameterBlock& p) { return p.lower.size()?p.lower[0]:-std::numeric_limits<double>::infinity(); };
                const auto upperBound=[](const ParameterBlock& p) { return p.upper.size()?p.upper[0]:std::numeric_limits<double>::infinity(); };
                // Ceres evaluates only the retained nonvisual factors in this path.
                cache.setBatchMode(VisualBatchMode::Reference);
                using Sparse=Eigen::SparseMatrix<double,Eigen::RowMajor,int>;
                using RowMatrix=Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
                ::ceres::CRSMatrix cpuJacobian;
                std::vector<double> cpuResiduals;
                RowMatrix cpuH(retained,retained);
                Eigen::VectorXd cpuG(retained);
                ::ceres::Solver::Summary summary;
                summary.linear_solver_type_used=scoped ? ::ceres::DENSE_QR : ::ceres::DENSE_SCHUR;
                const auto started=std::chrono::steady_clock::now();
                const auto elapsed=[](auto start) { return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(); };
                double lambda=1e-4,modelLambda=lambda,increase=2,cost=0,cpuCost=0;
                int acceptedSteps=0;
                bool newTopology=true,newPoint=true,converged=false,refresh=false;
                detail::VisualCudaBatch* gpu=nullptr;
                summary.num_jacobian_evaluations=0;
                summary.num_residual_evaluations=0;
                summary.jacobian_evaluation_time_in_seconds=0;
                summary.residual_evaluation_time_in_seconds=0;
                summary.linear_solver_time_in_seconds=0;
                for(int i=0;i<maxIterations;++i) {
                    if(i>=minIterations && i>0 && elapsed(started)>=seconds) break;
                    const bool chord=refresh;
                    // Freeze the entire curvature, including plane rows and
                    // damping, for this single chord correction. The ordinary
                    // LM damping schedule resumes at the next fresh model.
                    const bool sameSystem=chord && retained<=192;
                    if(!sameSystem) modelLambda=lambda;
                    refresh=false;
                    const auto linearStarted=std::chrono::steady_clock::now();
                    bool cpuValid=true;
                    if(newPoint) {
                        if(!timing.resident || newTopology) for(const auto& entry:variables) {
                            const auto& v=entry.second;
                            if(!chord) {
                                if(v.manifold) {
                                    if(!v.manifold->PlusJacobian(v.block->value.data(),lifts.data()+v.lift)) {
                                        reason="invalid manifold lift"; return false;
                                    }
                                } else for(int j=0;j<v.width;++j) lifts[v.lift+j*v.width+j]=1;
                            }
                            for(int j=0;j<v.width;++j) {
                                const double x=timing.resident?0:v.block->value[j];
                                lower[v.column+j]=lowerBound(*v.block)-x;
                                upper[v.column+j]=upperBound(*v.block)-x;
                            }
                        }
                        const auto launchStarted=std::chrono::steady_clock::now();
                        if(chord) {
                            if(!gpu || !gpu->refreshAcceptedGradient()) { reason="CUDA gradient refresh failed"; return false; }
                            ++timing.gradientUpdates;
                        } else if(timing.resident && !newTopology) {
                            if(!gpu->linearizeResident()) { reason="CUDA resident linearization failed"; return false; }
                        } else {
                            gpu=cache.linearizeSchur(layout,lifts,retained,int(pointKeys.size()),newTopology);
                            if(!gpu) { reason="CUDA visual normal assembly failed"; return false; }
                            if(newTopology && !gpu->configureRetained(retainedFactors)) {
                                reason="CUDA retained factor upload failed"; return false;
                            }
                            if(newTopology && timing.resident && !gpu->configureResident(gpuVariables,lower,upper)) {
                                reason="CUDA resident state upload failed"; return false;
                            }
                            if(!gpu->linearizeRetained()) { reason="CUDA retained normal assembly failed"; return false; }
                        }
                        if(timing.cpuFactors && !gpu->prepareMixedSolve()) {
                            reason="CUDA mixed normal download failed"; return false;
                        }
                        timing.gpuLaunchMs+=1000*elapsed(launchStarted);
                        newTopology=false;
                        // Overlap unsupported host factors with the device linearization.
                        const auto cpuStarted=std::chrono::steady_clock::now();
                        if(!cpuOptions.residual_blocks.empty()) {
                            cpuValid=evaluateHost(&cpuCost,&cpuResiduals,&cpuJacobian) &&
                                cpuJacobian.num_cols==retained;
                            if(cpuValid) {
                                const Eigen::Map<const Sparse> J(cpuJacobian.num_rows,cpuJacobian.num_cols,
                                    int(cpuJacobian.values.size()),cpuJacobian.rows.data(),cpuJacobian.cols.data(),cpuJacobian.values.data());
                                cpuH=Eigen::MatrixXd(J.transpose()*J);
                                cpuG=J.transpose()*Eigen::Map<const Eigen::VectorXd>(cpuResiduals.data(),cpuResiduals.size());
                            }
                        } else if(!timing.resident && planes.size()) {
                            if(!sameSystem) cpuH.setZero();
                            cpuG.setZero(); cpuCost=0;
                        }
                        if(cpuValid && !timing.resident && planes.size()) {
                            const bool first=!planes.reused() && !planes.rebuilt();
                            cpuValid=planes.accumulate(cpuCost,sameSystem?nullptr:&cpuH,&cpuG);
                            if(first) timing.historyHits=planes.reused();
                        }
                        timing.cpuNormalMs+=1000*elapsed(cpuStarted);
                        if(!chord) {
                            ++summary.num_jacobian_evaluations;
                            ++timing.linearizations;
                        }
                    }
                    detail::VisualSchurStep step;
                    const auto reduceStarted=std::chrono::steady_clock::now();
                    const bool reduced=cpuValid && gpu->solveOnline(modelLambda,timing.cpuFactors?cpuH.data():nullptr,
                        timing.cpuFactors?cpuG.data():nullptr,lower,upper,newPoint,step,
                        timing.resident && canRefresh && !chord && retained<=192 && maxIterations-i>=3);
                    if(timing.resident && !step.fromPair) ++timing.statusWaits;
                    if(step.fromPair) ++timing.pairedSteps;
                    const double stepSeconds=elapsed(reduceStarted);
                    timing.gpuStepWaitMs+=1000*stepSeconds;
                    timing.hostCholesky=step.hostCholesky;
                    timing.hostDownloads+=step.hostDownloads;
                    if(step.hostCholesky || timing.resident) {
                        if(step.reusedFactor) ++timing.factorReuse;
                        else ++timing.factorBuilds;
                    }
                    if(!cpuValid || !reduced) { reason=cpuValid?"CUDA Schur step failed":"retained factor evaluation failed"; return false; }
                    if(newPoint) {
                        const double linearizedCost=step.cost+cpuCost;
                        if(!std::isfinite(linearizedCost) ||
                            (i>0 && std::abs(linearizedCost-cost)>1e-8*std::max(1.0,cost))) {
                            reason="joint cost disagrees with accepted trial"; return false;
                        }
                        if(i==0) summary.initial_cost=cost=linearizedCost;
                        summary.jacobian_evaluation_time_in_seconds+=std::max(0.0,elapsed(linearStarted)-stepSeconds);
                    }
                    summary.linear_solver_time_in_seconds+=stepSeconds;
                    if(i>=minIterations && acceptedSteps>0 && elapsed(started)>=seconds) break;
                    const double predicted=step.predictedReduction;
                    double nextCost=0,gain=-1;
                    if(timing.resident) {
                        if(step.trialValid && step.maxIncrement<1e-10 && !chord) { converged=true; break; }
                        if(step.trialValid && predicted>0 && std::isfinite(predicted)) {
                            nextCost=step.trialCost;
                            gain=(cost-nextCost)/predicted;
                        }
                        ++summary.num_residual_evaluations;
                    } else {
                        const Eigen::Map<const Eigen::VectorXd> delta(step.increment,dimension);
                        if(!delta.allFinite()) { reason="nonfinite CUDA Schur step"; return false; }
                        const bool tiny=delta.lpNorm<Eigen::Infinity>()<1e-10;
                        if(chord && (tiny || !(predicted>0) || !std::isfinite(predicted))) {
                            ++timing.refreshRejected;
                            ::ceres::IterationSummary iteration; iteration.iteration=i+1;
                            summary.iterations.push_back(iteration);
                            continue; // rebuild at the accepted point before declaring convergence
                        }
                        if(tiny) { converged=true; break; }
                        if(!(predicted>0) || !std::isfinite(predicted)) {
                            lambda*=increase; increase*=2; newPoint=false;
                            ::ceres::IterationSummary iteration; iteration.iteration=i+1;
                            summary.iterations.push_back(iteration);
                            continue;
                        }
                        bool valid=true;
                        for(const auto& entry:variables) {
                            const auto& v=entry.second;
                            const auto& p=*v.block;
                            const double* x=accepted.data()+v.offset;
                            double* updated=candidate.data()+v.offset;
                            const double* increment=delta.data()+v.column;
                            if(v.manifold) valid=v.manifold->Plus(x,increment,updated) && valid;
                            else for(int j=0;j<v.width;++j) updated[j]=x[j]+increment[j];
                            if(p.lower.size() || p.upper.size()) *updated=std::clamp(*updated,lowerBound(p),upperBound(p));
                        }
                        if(valid) {
                            trial.write(candidate);
                            const auto costStarted=std::chrono::steady_clock::now();
                            double visual=0,nonvisual=0;
                            const bool visualValid=cache.schurTrialCost(visual);
                            const auto cpuStarted=std::chrono::steady_clock::now();
                            timing.gpuTrialMs+=1000*elapsed(costStarted);
                            if(visualValid && (cpuOptions.residual_blocks.empty() ||
                                evaluateHost(&nonvisual,nullptr,nullptr)) &&
                                (!planes.size() || planes.accumulate(nonvisual))) {
                                nextCost=visual+nonvisual;
                                if(std::isfinite(nextCost)) gain=(cost-nextCost)/predicted;
                            }
                            const double trialTime=elapsed(costStarted);
                            summary.residual_evaluation_time_in_seconds+=trialTime;
                            timing.cpuTrialMs+=1000*elapsed(cpuStarted);
                            ++summary.num_residual_evaluations;
                        }
                    }
                    ::ceres::IterationSummary iteration;
                    iteration.iteration=i+1;
                    summary.iterations.push_back(iteration);
                    if(std::isfinite(gain) && gain>(chord?.5:1e-3)) {
                        if(timing.resident) gpu->acceptResident();
                        else accepted.swap(candidate);
                        ++acceptedSteps;
                        converged=!chord && cost-nextCost<=1e-6*std::max(1.0,cost);
                        // Moving bearings depend on camera time. A larger
                        // clock correction needs a fresh lift and timed rays.
                        refresh=canRefresh && !converged &&
                            (cameraTime==variables.end() || std::abs(timing.resident?step.clockIncrement:step.increment[cameraTime->second.column])<=5e-5) &&
                            detail::sphere_batch::reuseAfterStep(chord,gain,maxIterations-i-1);
                        cost=nextCost;
                        lambda=std::max(1e-12,lambda*std::max(1.0/3,1-std::pow(2*gain-1,3)));
                        increase=2; newPoint=true;
                        if(converged) break;
                    } else {
                        if(!timing.resident) trial.write(accepted);
                        if(chord) {
                            ++timing.refreshRejected;
                            newPoint=true; // retry with fresh derivatives, never damp the stale model
                        } else {
                            // A speculative correction has overwritten the RHS.
                            // A rejected first trial must restore the model at the old point.
                            lambda*=increase; increase*=2; newPoint=step.paired;
                        }
                    }
                }
                if(!acceptedSteps && !converged) { reason="no acceptable CUDA Schur trial"; return false; }
                if(timing.resident) {
                    std::vector<double> finalValues;
                    if(!gpu->readResident(finalValues)) { reason="CUDA Schur solution download failed"; return false; }
                    size_t i=0;
                    for(const auto& entry:variables) {
                        const auto& state=gpuVariables[i++].state;
                        std::copy_n(finalValues.data()+state.offset,state.size,entry.second.block->value.data());
                    }
                }
                summary.final_cost=cost;
                summary.num_parameter_blocks=problem.NumParameterBlocks();
                summary.num_residual_blocks=problem.NumResidualBlocks()+deferredRows;
                summary.num_residuals=problem.NumResiduals()+2*deferredRows;
                summary.num_effective_parameters=dimension;
                summary.num_effective_parameters_reduced=dimension;
                summary.num_successful_steps=acceptedSteps;
                summary.num_unsuccessful_steps=int(summary.iterations.size())-acceptedSteps;
                summary.termination_type=converged ? ::ceres::CONVERGENCE : ::ceres::NO_CONVERGENCE;
                summary.message=timing.resident?"Device-resident CUDA solve":"CUDA solve with host factors";
                timing.reusedPlanes=planes.reused(); timing.rebuiltPlanes=planes.rebuilt();
                if(!scoped) planeHistory=timing.resident?nullptr:planes.history();
                trial.keep=true;
                result=std::move(summary);
                return true;
            }
        }
#endif
        BackendOptimizer::BackendOptimizer(const BackendOptions& o) : options_(o), marginalizer_(o) {
            options_.validate();
#ifdef CGMLI_ENABLE_CUDA_ORB
            if(o.visualBatchMode==VisualBatchMode::Cuda || o.visualBatchMode==VisualBatchMode::Hybrid ||
                o.visualBatchMode==VisualBatchMode::Schur || o.visualBatchMode==VisualBatchMode::Audit)
                visualCudaWorkspace_=std::make_shared<detail::VisualCudaWorkspace>();
#endif
        }
        ConstraintGradientReport BackendOptimizer::constraintGradients(const BackendGraph& graph,const std::vector<BlockKey>& keys) const {
            ConstraintGradientReport out; int columns=0;
            if(!graph.valid(&out.message)) return out;
            std::map<BlockKey,size_t> indices;
            for(auto key:keys) {
                const auto block=graph.blocks.find(key);
                if(block==graph.blocks.end() || !indices.emplace(key,out.keys.size()).second) {
                    out.message="gradient audit requires distinct existing blocks"; return out;
                }
                out.keys.push_back(key); out.offsets.push_back(columns); out.sizes.push_back(block->second.tangentSize());
                columns+=block->second.tangentSize();
            }
            for(auto& gradient:out.gradients) gradient=Eigen::VectorXd::Zero(columns);
            const auto accumulate=[&](const ::ceres::CostFunction& cost,const std::vector<BlockKey>& costKeys,
                const ::ceres::LossFunction* loss,size_t category) {
                bool incident=false; for(auto key:costKeys) incident=incident || indices.count(key)!=0;
                if(!incident) return true;
                const int rows=cost.num_residuals(); std::vector<const double*> x;
                std::vector<Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>> J(costKeys.size());
                std::vector<double*> requests(costKeys.size(),nullptr);
                for(size_t i=0;i<costKeys.size();++i) {
                    const auto& block=graph.blocks.at(costKeys[i]); x.push_back(block.value.data());
                    if(indices.count(costKeys[i])) { J[i].resize(rows,block.value.size()); requests[i]=J[i].data(); }
                }
                Eigen::VectorXd r(rows);
                if(!cost.Evaluate(x.data(),r.data(),requests.data()) || !r.allFinite()) return false;
                double rho[3]{r.squaredNorm(),1,0}; if(loss) loss->Evaluate(rho[0],rho);
                if(!std::isfinite(rho[1]) || rho[1]<0) return false;
                for(size_t i=0;i<costKeys.size();++i) if(requests[i]) {
                    if(!J[i].allFinite()) return false;
                    const auto& block=graph.blocks.at(costKeys[i]); const auto index=indices.at(costKeys[i]);
                    Eigen::VectorXd g=J[i].transpose()*r;
                    if(block.manifold) {
                        Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor> lift(block.value.size(),block.tangentSize());
                        if(!block.manifold->PlusJacobian(block.value.data(),lift.data())) return false;
                        g=(lift.transpose()*g).eval();
                    }
                    out.gradients[category].segment(out.offsets[index],out.sizes[index])+=rho[1]*g;
                }
                ++out.factors[category]; return true;
            };
            for(const auto& item:graph.factors) if(item.second.participates()) {
                const auto& f=item.second;
                const size_t category=f.kind==FactorKind::Visual?0:f.kind==FactorKind::Imu?1:f.kind==FactorKind::Lidar?2:4;
                if(!accumulate(*f.cost,f.keys,f.loss.get(),category)) { out.message="live gradient audit failed"; return out; }
            }
            if(graph.prior && !accumulate(*graph.prior,graph.prior->keys(),nullptr,3)) {
                out.message="prior gradient audit failed"; return out;
            }
            for(const auto& gradient:out.gradients) if(!gradient.allFinite()) { out.message="nonfinite audit gradient"; return out; }
            out.success=true; return out;
        }
        // 统计门控直接评估白化残差，不先经过 Huber/Cauchy；否则异常观测可能被鲁棒衰减掩盖。
        // 并行线程仅记录判定，汇合后按稳定条目顺序改生命周期；无效/非有限评估导致失败而非伪造有限误差。
        // Only native, immutable sphere costs are eligible. The sorted snapshot
        // owns its costs so a newly allocated factor cannot alias a retired one.
        // Store values in argument order, including inverse range, rig and td.
        struct BackendOptimizer::GateHistory {
            std::shared_ptr<const detail::MotionHistory> motion;
            struct Sample {
                FactorId id;
                std::shared_ptr<const ::ceres::CostFunction> cost;
                size_t begin;
                double energy;
            };
            std::vector<Sample> samples;
            std::vector<double> values;
            bool lookup(size_t& index,const FactorRecord& f,const double* const* args,double& energy) const {
                while(index<samples.size() && samples[index].id<f.id) ++index;
                if(index==samples.size() || samples[index].id!=f.id || samples[index].cost!=f.cost) return false;
                const auto& sample=samples[index];
                const auto* p=values.data()+sample.begin;
                for(int size:f.cost->parameter_block_sizes()) {
                    if(std::memcmp(*args++,p,size*sizeof(double))) return false;
                    p+=size;
                }
                energy=sample.energy;
                return true;
            }
            void save(const FactorRecord& f,const double* const* args,double energy) {
                samples.push_back({f.id,f.cost,values.size(),energy});
                for(int size:f.cost->parameter_block_sizes()) {
                    values.insert(values.end(),*args,*args+size);
                    ++args;
                }
            }
        };
        struct BackendOptimizer::GateWorkspace {
            struct Entry {
                FactorRecord* factor=nullptr;
                const ::ceres::CostFunction* cost=nullptr;
                size_t offset=0;
                double energy=0;
                uint8_t decision=0;
                bool invariant=false,evaluated=false,cacheable=false;
            };
            std::vector<Entry> entries;
            // Offsets survive growth during setup. The table and the borrowed
            // graph buffers are stable until the final post-refit gate returns.
            std::vector<const double*> parameters;
            std::vector<Eigen::VectorXd> buffers;
            int maxResidualSize=0;
            std::array<std::vector<double>,5> retained,excluded;
        };
        bool BackendOptimizer::statisticalGate(GateWorkspace& scratch,size_t& rejected,std::string& error,int threads,
            ResidualStatisticsArray& evaluated,ResidualStatisticsArray& admitted,double& statisticsMs,
            std::vector<FactorId>& rejectedLidar) const {
            auto& entries=scratch.entries;
            rejected=0;
            const size_t count=entries.size()<128?1:std::min<size_t>({4,size_t(threads),(entries.size()+31)/32});
            while(scratch.buffers.size()<count) scratch.buffers.emplace_back(scratch.maxResidualSize);
            std::atomic<size_t> next{0};
            const auto work=[&](size_t workerIndex) {
                auto& buffer=scratch.buffers[workerIndex];
                for(;;) {
                    const auto begin=next.fetch_add(32,std::memory_order_relaxed);
                    if(begin>=entries.size()) break;
                    for(size_t i=begin;i<std::min(begin+32,entries.size());++i) {
                        auto& entry=entries[i];
                        const auto& f=*entry.factor;
                        // A fixed input can reuse a verified sample or the
                        // result of a previous gate during this solve.
                        if(!f.participates() || (entry.invariant && entry.evaluated)) continue;
                        entry.evaluated=true;
                        const int n=entry.cost->num_residuals();
                        try {
                            if(!entry.cost->Evaluate(scratch.parameters.data()+entry.offset,buffer.data(),nullptr)
                                || !buffer.head(n).allFinite()) entry.decision=2;
                            else {
                                entry.energy=buffer.head(n).squaredNorm();
                                entry.decision=!std::isfinite(entry.energy)?2:entry.energy>f.nisThreshold?1:0;
                            }
                        } catch(...) { entry.decision=3; }
                    }
                }
            };
            parallelSlots(count,threads,work);

            const auto statisticsStarted=std::chrono::steady_clock::now();
            evaluated={}; admitted={};
            for(auto& values:scratch.retained) values.clear();
            for(auto& values:scratch.excluded) values.clear();
            // Keep factor-ID summation order, including the first maximum on ties.
            for(const auto& entry:entries) {
                if(entry.decision>=2) {
                    error=entry.decision==3?"measurement evaluation threw before robust loss":"measurement evaluation failed/nonfinite before robust loss";
                    return false;
                }
                auto& f=*entry.factor;
                if(!f.participates()) continue;
                const size_t category=f.kind==FactorKind::Visual?0:f.kind==FactorKind::Imu?1:f.kind==FactorKind::Lidar?2:4;
                double rho[3]{entry.energy,1,0};
                if(f.loss) f.loss->Evaluate(entry.energy,rho);
                const auto accumulate=[&](ResidualStatistics& s) {
                    ++s.factors; s.components+=f.cost->num_residuals();
                    s.squaredNorm+=entry.energy; s.robustCost+=0.5*rho[0];
                    if(entry.energy>s.maxNis) { s.maxNis=entry.energy; s.worstFactor=f.id; }
                };
                accumulate(evaluated[category]);
                if(entry.decision==1) {
                    ++evaluated[category].overGate;
                    scratch.excluded[category].push_back(entry.energy);
                    f.lifecycle=FactorLifecycle::Rejected; f.reason="whitened pre-loss NIS gate"; ++rejected;
                    if(f.kind==FactorKind::Lidar) rejectedLidar.push_back(f.id);
                } else {
                    accumulate(admitted[category]);
                    scratch.retained[category].push_back(entry.energy);
                }
            }
            const auto quantiles=[](ResidualStatistics& stats,std::vector<double>& values) {
                if(values.empty()) return;
                auto median=values.begin()+values.size()/2;
                auto p95=values.begin()+(size_t(std::ceil(0.95*values.size()))-1);
                std::nth_element(values.begin(),median,values.end());
                if(p95>median) std::nth_element(median+1,p95,values.end());
                stats.medianNis=*median; stats.p95Nis=*p95;
            };
            for(size_t i=0;i<evaluated.size();++i) {
                auto& kept=scratch.retained[i];
                const auto& removed=scratch.excluded[i];
                quantiles(admitted[i],kept);
                if(removed.empty()) evaluated[i]=admitted[i];
                else {
                    kept.insert(kept.end(),removed.begin(),removed.end());
                    quantiles(evaluated[i],kept);
                }
            }
            statisticsMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-statisticsStarted).count();
            return true;
        }
        SolveReport BackendOptimizer::optimize(BackendGraph& graph, const SolutionValidator& validator, const SolveBudget& requested) const {
            return optimizeImpl(graph,validator,requested,true);
        }
        // 独立的两帧轻量通道：仅选与最近两状态有关的因子，冻结其余块，并要求当前视觉和两段 IMU 桥接支持。
        // 提交 pose 与速度时不改偏置；此通道不是 FixedLagBackend::refineFrontendState 的单最新帧局部优化。
        SolveReport BackendOptimizer::optimizeLatestTwo(BackendGraph& graph,const SolveBudget& requested,
            const LandmarkStore* observations,StateId previous,StateId latest) const {
            const std::array<BlockKey,4> freeBlocks{BlockKey::pose(previous),BlockKey::speedBias(previous),
                BlockKey::pose(latest),BlockKey::speedBias(latest)};
            const auto isFree=[&](BlockKey key) {
                return std::find(freeBlocks.begin(),freeBlocks.end(),key)!=freeBlocks.end();
            };
            const auto touches=[&](const auto& keys) {
                return std::any_of(keys.begin(),keys.end(),isFree);
            };
            BackendGraph local;
            const auto addBlocks=[&](const auto& keys) {
                for(auto key:keys) {
                    auto [entry,inserted]=local.blocks.try_emplace(key,graph.blocks.at(key));
                    if(inserted) entry->second.constant=!isFree(key);
                }
            };
            for(const auto& item:graph.factors) if(item.second.participates() && touches(item.second.keys)) {
                local.factors.emplace(item.first,item.second);
                addBlocks(item.second.keys);
            }
            if(graph.prior && touches(graph.prior->keys())) {
                local.prior=graph.prior;
                addBlocks(graph.prior->keys());
            }
            const auto hasSupport=[&](const BackendGraph& candidate,std::string& reason) {
                for(auto key:freeBlocks) if(!candidate.blocks.count(key)) {
                    reason="missing pose or velocity block in two-frame solve";
                    return false;
                }
                std::set<BlockKey> seen;
                for(const auto& item:candidate.factors) {
                    const auto& f=item.second;
                    if(f.kind!=FactorKind::Visual || f.sensorEpoch!=latest || !f.participates()) continue;
                    for(auto key:f.keys) if(key.kind==BlockKind::Landmark) seen.insert(key);
                    if(seen.size()>=6) return true;
                }
                reason="fewer than six current landmarks in two-frame solve";
                return false;
            };
            SolveReport out;
            if(!hasSupport(local,out.message)) return out;
            // Identify each IMU edge by its directed endpoints before solving the local graph.
            const FactorRecord* oldImu=nullptr;
            const FactorRecord* newImu=nullptr;
            size_t imuCount=0;
            for(const auto& item:local.factors) {
                const auto& f=item.second;
                if(f.kind!=FactorKind::Imu) continue;
                ++imuCount;
                if(f.keys.size()!=4 || f.cost->num_residuals()!=15) continue;
                if(f.keys[2]==BlockKey::pose(previous)) oldImu=&f;
                if(f.keys[0]==BlockKey::pose(previous) && f.keys[2]==BlockKey::pose(latest)) newImu=&f;
            }
            if(imuCount!=2 || !oldImu || !newImu) {
                out.message="two-frame IMU bridge missing";
                return out;
            }
            const auto imuNis=[&](const FactorRecord& f) {
                std::array<const double*,4> parameters;
                for(size_t i=0;i<parameters.size();++i) parameters[i]=local.blocks.at(f.keys[i]).value.data();
                Eigen::Matrix<double,15,1> residual;
                if(!f.cost->Evaluate(parameters.data(),residual.data(),nullptr))
                    return std::numeric_limits<double>::quiet_NaN();
                return residual.squaredNorm();
            };
            SolveReport::ImuEdgeNis oldNis,newNis;
            oldNis.factor=oldImu->id; oldNis.before=imuNis(*oldImu);
            newNis.factor=newImu->id; newNis.before=imuNis(*newImu);
            if(!std::isfinite(oldNis.before) || !std::isfinite(newNis.before)) {
                out.lightweightOldImu=oldNis; out.lightweightNewImu=newNis;
                out.message="two-frame IMU residual invalid before solve";
                return out;
            }
            SolveBudget budget=requested;
            budget.maxIterations=std::min(3,requested.maxIterations.value_or(options_.maxIterations));
            budget.minIterations=std::min(1,requested.minIterations.value_or(0));
            budget.timeSeconds=std::min(0.008,requested.timeSeconds.value_or(options_.maxSolverTimeSeconds));
            budget.numThreads=std::min(2,requested.numThreads.value_or(options_.numThreads));
            budget.cameraRotationOnly=false;
            budget.lidarRotationOnly=false;
            budget.calibrationBlockViolation={};
            out=optimizeImpl(local,hasSupport,budget,false,observations,latest);
            out.lightweightOldImu=oldNis;
            out.lightweightNewImu=newNis;
            if(!out.accepted) return out;
            out.lightweightOldImu.after=imuNis(*oldImu);
            out.lightweightNewImu.after=imuNis(*newImu);
            // Report both NIS values for diagnostics and require a valid IMU bridge.
            if(!oldImu->participates() || !newImu->participates()
                || !std::isfinite(out.lightweightOldImu.after) || !std::isfinite(out.lightweightNewImu.after)) {
                out.accepted=false;
                out.termination=SolveTermination::Failure;
                out.message="two-frame IMU bridge invalid after solve";
                return out;
            }
            constexpr double newImuNisLimit=60.0;
            if(requested.gateLightweightNewImuNis && out.lightweightNewImu.after>newImuNisLimit) {
                out.accepted=false;
                out.termination=SolveTermination::Failure;
                out.message="new IMU edge residual exceeded lightweight health gate";
                return out;
            }
            for(auto key:freeBlocks) {
                auto& value=graph.blocks.at(key).value;
                const auto& solved=local.blocks.at(key).value;
                if(key.kind==BlockKind::SpeedBias) value.head<3>()=solved.head<3>();
                else value=solved;
            }
            for(auto& item:local.factors) if(item.second.lifecycle==FactorLifecycle::Rejected) {
                auto& live=graph.factors.at(item.first);
                live.lifecycle=FactorLifecycle::Rejected;
                live.reason=std::move(item.second.reason);
            }
            return out;
        }
        // 求解事务主体：按请求覆盖预算，备份数值，建立借用工作区，执行门控/求解/refit，再做数值与用户验收。
        // 因子删除后的下一轮须对新的活动集合重新评估基线；拒绝或异常时依靠恢复路径撤销候选数值。
        SolveReport BackendOptimizer::optimizeImpl(BackendGraph& graph,const SolutionValidator& validator,
            const SolveBudget& requested,bool validateInput,const LandmarkStore* observations,StateId currentFrame) const {
            SolveReport out;
            const bool scoped=requested.latestTwoPoseVelocityOnly && currentFrame.isInitialised();
            out.analyticVisualJacobians=options_.analyticVisualJacobians;
            const int maxIterations=requested.maxIterations.value_or(options_.maxIterations);
            const int minIterations=requested.minIterations.value_or(0);
            const int numThreads=requested.numThreads.value_or(options_.numThreads);
            const double timeLimit=requested.timeSeconds.value_or(options_.maxSolverTimeSeconds);
            if(maxIterations<1 || minIterations<0 || minIterations>maxIterations || numThreads<1
                || !std::isfinite(timeLimit) || timeLimit<=0) { out.message="invalid per-step solve budget"; return out; }
            // max<double> is the pipeline's disabled-budget sentinel. Keep its
            // millisecond diagnostic finite; zero means effectively unlimited.
            out.ceresTimeLimitMs=timeLimit<std::numeric_limits<double>::max()/1000.0?timeLimit*1000.0:0.0;
            const auto validationStarted=std::chrono::steady_clock::now();
            if (validateInput && !graph.valid(&out.message)) return out;
            const auto checkpointStarted=std::chrono::steady_clock::now();
            out.validationMs=std::chrono::duration<double,std::milli>(checkpointStarted-validationStarted).count();
            // 数值检查点保存所有参数和因子生命周期，不复制不可变 cost 对象。
            // RAII 析构兜底恢复；显式失败先销毁借用参数内存的 Ceres 工作区，再恢复值与标记。
            struct NumericCheckpoint {
                struct Block { ParameterBlock* parameter; size_t offset; };
                struct Factor { FactorRecord* record; FactorLifecycle lifecycle; std::string reason; };
                std::vector<Block> blocks; std::vector<double> values; std::vector<Factor> factors;
                bool committed=false,restored=false;
                explicit NumericCheckpoint(BackendGraph& source) {
                    size_t count=0; for(const auto& p:source.blocks) count+=size_t(p.second.value.size());
                    values.reserve(count); blocks.reserve(source.blocks.size()); factors.reserve(source.factors.size());
                    for(auto& p:source.blocks) {
                        blocks.push_back({&p.second,values.size()});
                        values.insert(values.end(),p.second.value.data(),p.second.value.data()+p.second.value.size());
                    }
                    for(auto& f:source.factors) factors.push_back({&f.second,f.second.lifecycle,f.second.reason});
                }
                void restore() {
                    if(restored || committed) return;
                    for(const auto& p:blocks) std::copy(values.begin()+p.offset,
                        values.begin()+p.offset+size_t(p.parameter->value.size()),p.parameter->value.data());
                    for(auto& f:factors) { f.record->lifecycle=f.lifecycle; f.record->reason.swap(f.reason); }
                    restored=true;
                }
                ~NumericCheckpoint() { restore(); }
            } checkpoint(graph);
            std::unique_ptr<detail::SolveWorkspace> workspace;
            out.checkpointMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-checkpointStarted).count();
            // Values and lifecycle flags are copied; cost objects are shared and must remain
            // immutable. Rollback cannot undo arbitrary mutations made inside an external cost.
            const auto rollback = [&](const std::string& why) {
                // Drop every Ceres view BEFORE restoring/resizing graph buffers.
                workspace.reset(); checkpoint.restore(); out.message = why;
                out.accepted=false; out.termination=SolveTermination::Failure; out.unrefittedOutliers=0;
                return out;
            };
            const auto gateSetupStarted=std::chrono::steady_clock::now();
            VisualEvaluationCache gateVisualCache;
            const auto timeBlock=graph.blocks.find({BlockKind::CameraTimeOffset,0});
            const bool fixedCameraTime=timeBlock==graph.blocks.end() || timeBlock->second.constant;
            std::vector<std::unique_ptr<::ceres::CostFunction>> gateAdapters;
            GateWorkspace gateScratch;
            gateScratch.entries.reserve(graph.factors.size());
            gateScratch.parameters.reserve(4*graph.factors.size());
            std::vector<const double*> visualParameters;
            auto nextPlanes=std::atomic_load(&planeHistory_);
            bool publishPlanes=false;
            const auto history=requested.conditionOnHistory?std::atomic_load(&gateHistory_):nullptr;
            std::shared_ptr<const detail::MotionHistory> nextMotion;
            size_t cursor=0,hitCount=0,visualCount=0,fixedImu=0,fixedLidar=0;
            bool hasLidar=false;
            std::vector<const FactorRecord*> active;
            active.reserve(graph.factors.size());
            for(auto& item:graph.factors) if(item.second.participates()) {
                auto& f=item.second;
                auto& entry=gateScratch.entries.emplace_back();
                entry.factor=&f; entry.cost=f.cost.get();
                entry.offset=gateScratch.parameters.size();
                gateScratch.maxResidualSize=std::max(gateScratch.maxResidualSize,f.cost->num_residuals());
                entry.invariant=requested.conditionOnHistory;
                for(auto key:f.keys) {
                    auto& block=graph.blocks.at(key);
                    gateScratch.parameters.push_back(block.value.data());
                    entry.invariant=entry.invariant && block.constant;
                }
                if(!entry.invariant) active.push_back(&f);
                hasLidar|=f.kind==FactorKind::Lidar;
                // A scan is anchored one epoch behind the image. Its rows
                // usually leave the free system together. Reuse their exact
                // post-fit NIS only while all inputs are bit-identical.
                const bool visual=f.kind==FactorKind::Visual;
                visualCount+=visual;
                entry.cacheable=f.kind==FactorKind::Lidar || f.kind==FactorKind::Imu;
                if((visual || entry.cacheable) && entry.invariant && history &&
                   history->lookup(cursor,f,gateScratch.parameters.data()+entry.offset,entry.energy)) {
                    entry.evaluated=entry.cacheable=true;
                    entry.decision=entry.energy>f.nisThreshold?1:0;
                    hitCount+=visual;
                    fixedLidar+=f.kind==FactorKind::Lidar;
                    fixedImu+=f.kind==FactorKind::Imu;
                    continue;
                }
                if(visual) {
                    visualParameters.assign(gateScratch.parameters.begin()+entry.offset,gateScratch.parameters.end());
                    auto cost=cacheWindowVisualCost(*f.cost,visualParameters,gateVisualCache,options_.cacheVisualPairs,
                        fixedCameraTime);
                    if(cost) { entry.cacheable=true; entry.cost=cost.get(); gateAdapters.push_back(std::move(cost)); }
                }
            }
            // No block buffers or factor nodes are resized/erased by the optimizer.
            // These borrowed pointers expire before any rollback or caller mutation.
            out.gateSetupMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-gateSetupStarted).count();
            const auto priorStatistics=[&](ResidualStatisticsArray& statistics) {
                if(!graph.prior) return true;
                std::vector<const double*> parameters; for(auto key:graph.prior->keys()) parameters.push_back(graph.blocks.at(key).value.data());
                Eigen::VectorXd r(graph.prior->num_residuals());
                if(!graph.prior->Evaluate(parameters.data(),r.data(),nullptr) || !r.allFinite()) return false;
                auto& s=statistics[3]; s.factors=1; s.components=r.size(); s.squaredNorm=r.squaredNorm();
                s.maxNis=s.medianNis=s.p95Nis=s.squaredNorm; s.robustCost=0.5*s.squaredNorm; return std::isfinite(s.squaredNorm);
            };
            const auto gate=[&](size_t& rejected,ResidualStatisticsArray& evaluated,double& phaseMs,
                 std::vector<FactorId>& rejectedLidar,ResidualStatisticsArray& admitted) {
                const auto beginning=std::chrono::steady_clock::now();
                // Explicit refresh at graph values: the last Ceres trial need not
                // be the accepted state. Never reuse loss-corrected residuals.
                gateVisualCache.PrepareForEvaluation(false,true);
                const bool valid=statisticalGate(gateScratch,rejected,out.message,numThreads,evaluated,admitted,out.residualStatisticsMs,rejectedLidar);
                const double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-beginning).count();
                phaseMs+=elapsed; out.gatingMs+=elapsed;
                out.gateVisualPrepareMs=gateVisualCache.posePrepareMs+gateVisualCache.cameraPrepareMs
                    +gateVisualCache.pairPrepareMs+gateVisualCache.timedAnchorPrepareMs;
                return valid;
            };
            out.preNisSkipped=requested.skipPreNis;
            if (!requested.skipPreNis) {
                if (!gate(out.preRejected,out.preGateResiduals,out.preNisMs,out.lidarPreRejected,out.preSolveResiduals)) return rollback(out.message);
                const auto statisticsStarted=std::chrono::steady_clock::now();
                if(!priorStatistics(out.preGateResiduals)) return rollback("invalid historical prior residual statistics");
                out.preSolveResiduals[3]=out.preGateResiduals[3]; out.residualStatisticsValid=true;
                out.residualStatisticsMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-statisticsStarted).count();
            }
            // Only the variable-dependent set enters the solve. Filtering once
            // avoids rediscovering the frozen subgraph on each build and refit.
            int remaining = maxIterations;
            uint64_t newest=0;
            for(const auto& item:graph.blocks) if(item.first.kind==BlockKind::Pose) newest=std::max(newest,item.first.id);
            out.factorProfiled=VLOG_IS_ON(1) || (newest && newest%30==0);
            // 预算耗尽后仍可接受最后可用状态，但必须确有残差/先验支持，并再次通过标定和应用质量验收。
            // accepted 是这些门控之后的事务结论；SolverFinished/TimeBudget/IterationBudget 只是停止原因。
            const auto acceptCandidate=[&](SolveTermination termination,const std::string& message) {
                // A limit is not a numerical failure. Accept only a usable Ceres
                // state whose CLEANED graph still passes every normal quality gate.
                bool constrained=bool(graph.prior);
                for(const auto& item:graph.factors) constrained=constrained || item.second.participates();
                if(!out.passes || !constrained) return rollback("no usable constrained solution at solve limit");
                // Bounds/finiteness were checked after Solve; gating only changes
                // factor lifecycle, so do not repeat full graph validation here.
                try {
                    if (requested.calibrationBlockViolation) {
                        std::string violations;
                        for (const auto& item : graph.blocks) {
                            if (!item.first.isCalibration() || item.second.constant) continue;
                            const auto reason = requested.calibrationBlockViolation(item.second);
                            if (reason.empty()) continue;
                            out.rejectedCalibration.push_back(item.first);
                            if (!violations.empty()) violations += ", ";
                            violations += reason;
                        }
                        if (!out.rejectedCalibration.empty()) return rollback(violations);
                    }
                    if(validator && !validator(graph,out.message))
                        return rollback(out.message.empty()?"application quality gate rejected candidate":out.message);
                } catch(const std::exception& e) { return rollback(std::string("solution validator failed: ")+e.what()); }
                if(hasLidar && visualCount && !scoped) {
                    auto next=std::make_shared<GateHistory>();
                    next->motion=std::move(nextMotion);
                    next->samples.reserve(gateScratch.entries.size());
                    next->values.reserve(gateScratch.entries.size()*24);
                    for(const auto& e:gateScratch.entries) if(e.cacheable && e.evaluated && e.factor->participates())
                        next->save(*e.factor,gateScratch.parameters.data()+e.offset,e.energy);
                    if(out.factorProfiled) LOG(INFO)<<"[VisualGate] frame="<<currentFrame.value()
                        <<" reused="<<hitCount<<" cached_total="<<next->samples.size()<<" variable_factors="<<active.size()
                        <<" fixed_lidar="<<fixedLidar<<" fixed_imu="<<fixedImu;
                    std::atomic_store(&gateHistory_,std::shared_ptr<const GateHistory>(std::move(next)));
                }
                if(publishPlanes) std::atomic_store(&planeHistory_,std::move(nextPlanes));
                checkpoint.committed=true; out.accepted=true; out.termination=termination; out.message=message;
                return out;
            };
            // 每轮使用共享剩余预算，提前留一部分迭代给可能的外点清理后重拟合。
            // timeRemaining 仅扣求解时间；门控、构图、轮间验证耗时另计，不能据此推断整帧实时墙钟。
#ifdef CGMLI_ENABLE_CUDA_ORB
            bool nativeRefit=false,deferVisual=false;
#endif
            for (int pass = 0; pass <= options_.maxOutlierRefits; ++pass) {
                // Reserve some of the remaining iteration allowance for possible outlier refits.
                // The initial pass can therefore stop below maxIterations even without outliers.
                // Only completed nonlinear solve passes consume time. Gate evaluation,
                // Problem construction and inter-pass validation do not.
                const double timeRemaining = timeLimit - out.ceresMs*1e-3;
                const int minimumRemaining=std::max(0,minIterations-out.iterations);
                if (remaining <= 0 || (timeRemaining <= 0 && minimumRemaining==0)) {
                    return acceptCandidate(timeRemaining<=0?SolveTermination::TimeBudget:SolveTermination::IterationBudget,
                        "solve allowance exhausted; accepted last usable state after outlier cleanup");
                }
                const int reserve = std::min(options_.maxOutlierRefits - pass,
                    std::max(0,remaining-std::max(1,minimumRemaining)));
                const int budget = remaining - std::max(0, reserve);
                ::ceres::Solver::Summary summary;
                bool hasResidual = false;
                {
                    const auto buildStarted=std::chrono::steady_clock::now();
                    if(!workspace) workspace=std::make_unique<detail::SolveWorkspace>(marginalizer_.context_.get());
                    auto& counters=workspace->counters; auto& adapters=workspace->adapters;
                    auto& problem=*workspace->problem;
                    const auto profiled=[&](::ceres::CostFunction* cost,size_t category)->::ceres::CostFunction* {
                        if(!out.factorProfiled) return nullptr;
                        adapters.emplace_back(std::make_unique<detail::ProfiledCost>(cost,counters[category]));
                        return adapters.back().get();
                    };
                    // Add only used parameters. Do not feed disconnected states to Ceres as unconstrained variables.
                    auto& used=workspace->used;
                    if(!workspace->built) {
                        const auto batchMode=requested.conditionOnHistory || (scoped && options_.visualBatchMode!=VisualBatchMode::Schur)?
                            VisualBatchMode::Reference:options_.visualBatchMode;
                        const bool audit=batchMode==VisualBatchMode::Audit &&
                            (!currentFrame.isInitialised() || currentFrame.value()%30==0);
                         if(batchMode==VisualBatchMode::Cuda || batchMode==VisualBatchMode::Hybrid ||
                             batchMode==VisualBatchMode::Schur || audit)
                            workspace->visualCache.configureBatch(batchMode,visualCudaWorkspace_);
                        for(const auto* f:active) if(f->participates())
                            used.insert(f->keys.begin(),f->keys.end());
                        if (graph.prior) used.insert(graph.prior->keys().begin(), graph.prior->keys().end());
                        // Schur group zero must be an independent set in EVERY residual,
                        // including the historical prior. Never split/approximate a prior
                        // merely to obtain the faster solver. Frozen landmarks are excluded.
                        std::set<BlockKey> eliminate;
                        for(auto key:used) if(key.kind==BlockKind::Landmark && !graph.blocks.at(key).constant) eliminate.insert(key);
                        const auto independent=[&](const auto& keys) {
                            size_t count=0; for(auto key:keys) if(eliminate.count(key) && ++count>1) return false;
                            return true;
                        };
                        bool schur=!eliminate.empty() && (!graph.prior || independent(graph.prior->keys()));
                        bool retainedVariable=false;
                        for(auto key:used) retainedVariable=retainedVariable || (!graph.blocks.at(key).constant && !eliminate.count(key));
                        schur=schur && retainedVariable;
                        if(schur) for(const auto* f:active)
                            if(f->participates() && !independent(f->keys)) { schur=false; break; }
                        out.schurIndependent=schur; out.activeLandmarks=eliminate.size();
                        workspace->schur=schur;
                        if(graph.prior) {
                            out.priorRows=int(graph.prior->squareRootInformation().rows());
                            out.priorColumns=int(graph.prior->squareRootInformation().cols());
                        }
                        for (auto k : used) {
                            auto& block = graph.blocks.at(k);
                            detail::addBlock(problem, block, true);
                            if(scoped && k.kind==BlockKind::SpeedBias && !block.constant) {
                                // Both velocity blocks share the same bias mask. Keep the canonical graph layout.
                                if(!workspace->velocityManifold)
                                    workspace->velocityManifold=std::make_unique<::ceres::SubsetManifold>(
                                        9,std::vector<int>{3,4,5,6,7,8});
                                problem.SetManifold(block.value.data(),workspace->velocityManifold.get());
                            }
                            if (!block.constant && ((requested.cameraRotationOnly && k.kind==BlockKind::CameraExtrinsic)
                                || (requested.lidarRotationOnly && k.kind==BlockKind::LidarExtrinsic))) {
                                // Only this Ceres problem uses the restricted tangent. The graph,
                                // marginalizer and FEJ prior keep the canonical six-dimensional tangent.
                                if(!workspace->rigRotationManifold)
                                    workspace->rigRotationManifold = std::make_unique<detail::SolveWorkspace::RigRotationManifold>(
                                        ::ceres::SubsetManifold(3, {0, 1, 2}), LeftSO3Manifold());
                                problem.SetManifold(block.value.data(), workspace->rigRotationManifold.get());
                            }
                        }
                        std::vector<::ceres::ResidualBlockId> auditedVisual;
#ifdef CGMLI_ENABLE_CUDA_ORB
                        deferVisual=hasLidar && !scoped && schur && requested.allowOnlineSchur &&
                            batchMode==VisualBatchMode::Schur;
#endif
                        for(const auto* factor:active) if(factor->participates()) {
                            const auto previousBatchSize=audit?workspace->visualCache.batchFactors():0;
                            const auto kind=factor->kind;
                            const size_t category=kind==FactorKind::Visual?0:kind==FactorKind::Imu?1:kind==FactorKind::Lidar?2:4;
                            ::ceres::CostFunction* evaluated=factor->cost.get();
                            if(kind==FactorKind::Visual) {
                                std::vector<const double*> parameters;
                                unsigned derivatives=0;
                                for(auto key:factor->keys) {
                                    const auto& block=graph.blocks.at(key);
                                    if(!block.constant && parameters.size()<5) derivatives|=1u<<parameters.size();
                                    parameters.push_back(block.value.data());
                                }
#ifdef CGMLI_ENABLE_CUDA_ORB
                                // The native Schur solver consumes the packed rows directly.
                                // A null handle denotes a visual cost still owned by the graph.
                                if(deferVisual && bindWindowVisualBatch(*evaluated,parameters,workspace->visualCache,derivatives)) {
                                    workspace->residuals.emplace_hint(workspace->residuals.end(),factor->id,nullptr);
                                    continue;
                                }
#endif
                                auto cached=cacheWindowVisualCost(*evaluated,parameters,workspace->visualCache,options_.cacheVisualPairs,
                                    fixedCameraTime,derivatives);
                                if(cached) { evaluated=cached.get(); adapters.push_back(std::move(cached)); }
                            }
                            auto* measured=profiled(evaluated,category);
                            const auto residual=detail::addFactor(problem, graph, *factor,measured?measured:evaluated);
                            workspace->residuals[factor->id]=residual;
                            if(audit && workspace->visualCache.batchFactors()>previousBatchSize)
                                auditedVisual.push_back(residual);
                        }
                         if (graph.prior) {
                             workspace->priorResidual=detail::addPrior(problem,graph,profiled(graph.prior.get(),3));
                             workspace->hasPrior=true;
                         }
                        if(audit && workspace->visualCache.batchFactors()) {
                            std::vector<double*> variables;
                            std::vector<int> retained,eliminated;
                            int column=0;
                            for(auto key:used) {
                                auto& block=graph.blocks.at(key);
                                if(block.constant) continue;
                                variables.push_back(block.value.data());
                                const int width=problem.ParameterBlockTangentSize(block.value.data());
                                auto& target=(schur && eliminate.count(key) && width==1)?eliminated:retained;
                                for(int j=0;j<width;++j) target.push_back(column++);
                            }
                            const auto verification=detail::auditVisualWindow(problem,workspace->visualCache,variables,
                                retained,eliminated,auditedVisual,options_.visualHuberScale);
                            LOG(INFO)<<"[VisualBatchAudit] frame="<<currentFrame.value()
                                <<" visual_factors="<<workspace->visualCache.batchFactors()
                                <<" host="<<verification.host<<" cuda="<<verification.cuda
                                <<" normal="<<verification.normal<<" schur="<<verification.schur
                                <<" residual="<<verification.residual<<" jacobian="<<verification.jacobian
                                <<" normal_H="<<verification.normalH<<" normal_g="<<verification.normalG
                                <<" reduced_H="<<verification.reducedH<<" reduced_g="<<verification.reducedG
                                <<" direct_normal="<<verification.direct<<" direct_H="<<verification.directH
                                <<" direct_g="<<verification.directG<<" direct_step="<<verification.directStep;
                            for(auto& counter:counters) counter.reset();
                        }
                        workspace->built=true; ++out.problemBuilds;
                    } else {
                        // Post-fit NIS only removes measurements; it cannot introduce
                        // a new dependency or break a previously valid Schur ordering.
#ifdef CGMLI_ENABLE_CUDA_ORB
                        if(nativeRefit) {
                            // Both the initial bindings and the direct layout iterate in factor-ID
                            // order. Keep Ceres handles valid in case the new partition falls back.
                            std::vector<uint8_t> keep;
                            keep.reserve(workspace->visualCache.batchFactors());
                            for(const auto& item:workspace->residuals) {
                                const auto& f=graph.factors.at(item.first);
                                if(f.kind==FactorKind::Visual) keep.push_back(f.participates());
                            }
                            nativeRefit=workspace->visualCache.retainBatchRows(keep);
                        }
#endif
                        for(auto it=workspace->residuals.begin();it!=workspace->residuals.end();) {
                            if(!graph.factors.at(it->first).participates()) {
                                if(it->second) problem.RemoveResidualBlock(it->second);
                                it=workspace->residuals.erase(it);
                            } else ++it;
                        }
                        std::set<BlockKey> stillUsed;
                        for(const auto* f:active) if(f->participates())
                            stillUsed.insert(f->keys.begin(),f->keys.end());
                        if(graph.prior) stillUsed.insert(graph.prior->keys().begin(),graph.prior->keys().end());
                        // Removing the last residual of a landmark must not leave an
                        // unused elimination group or an unconstrained Ceres buffer.
                        for(auto key:used) if(!stillUsed.count(key)) problem.RemoveParameterBlock(graph.blocks.at(key).value.data());
                        used=std::move(stillUsed);
                        bool landmarkVariable=false,retainedVariable=false; out.activeLandmarks=0;
                        for(auto key:used) if(!graph.blocks.at(key).constant) {
                            if(key.kind==BlockKind::Landmark) { landmarkVariable=true; ++out.activeLandmarks; }
                            else retainedVariable=true;
                        }
                        workspace->schur=workspace->schur && landmarkVariable && retainedVariable;
                        out.schurIndependent=workspace->schur;
                        ++out.problemReuses;
                    }
                    out.peakLandmarks=std::max(out.peakLandmarks,out.activeLandmarks);
                    const bool schur=workspace->schur;
                    hasResidual=workspace->hasPrior || !workspace->residuals.empty();
                    out.problemBuildMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-buildStarted).count();
                    if (hasResidual) {
                        if (observations) {
                            // Count the same variable blocks as activeLandmarks at each pass.
                            // The store guarantees one observation per landmark, frame and camera.
                            auto& counts=out.activeLandmarksByCamera;
                            counts.clear();
                            for (const auto& key : observations->inFrame(currentFrame)) {
                                const auto& observation=*observations->find(key);
                                const BlockKey block{BlockKind::Landmark,observation.landmark.value()};
                                if (!used.count(block) || graph.blocks.at(block).constant
                                    || observation.use==ObservationUse::Absorbed) continue;
                                const auto& landmark=*observations->find(observation.landmark);
                                if (!(key==landmark.anchor)) {
                                    const auto factor=graph.factors.find(observation.factorId);
                                    if (factor==graph.factors.end() || !factor->second.participates()) continue;
                                }
                                if (counts.size()<=key.cameraIndex) counts.resize(key.cameraIndex+1);
                                ++counts[key.cameraIndex];
                            }
                        }
                        ::ceres::Solver::Options solver;
                        solver.trust_region_strategy_type = ::ceres::LEVENBERG_MARQUARDT;
                        // Positive inverse-range bounds trigger Ceres' projected Armijo
                        // line search. Quadratic interpolation reuses the initial slope;
                        // unlike CUBIC, it needs no gradient at each trial point. Keep
                        // the bounds and normal step-acceptance/backtracking checks.
                        solver.line_search_interpolation_type = ::ceres::QUADRATIC;
                        out.lineSearchInterpolation = ::ceres::LineSearchInterpolationTypeToString(solver.line_search_interpolation_type);
                        solver.linear_solver_type = ::ceres::DENSE_QR;
                        // Prefer an available sparse normal-equation backend. Do not blindly use
                        // a Schur landmark ordering: a historical dense prior can couple several
                        // landmark blocks in one residual, violating Schur's independent-set rule.
                        // At startup or after loss of visual support a dense Schur
                        // request may have no depth variables left to eliminate.
                        // Bound both dimensions so a tall LiDAR problem stays sparse.
                        // The residuals, manifold, LM damping and gates are unchanged.
                        const bool smallJoint=!scoped && options_.linearSolver==BackendLinearSolver::DenseSchur
                            && out.activeLandmarks==0 && problem.NumParameters()<=192 && problem.NumResiduals()<=512;
                        if(requested.conditionOnHistory || smallJoint) {
                            solver.linear_solver_type=::ceres::DENSE_NORMAL_CHOLESKY;
                            solver.dense_linear_algebra_library_type=::ceres::EIGEN;
                        } else if(!scoped && options_.linearSolver==BackendLinearSolver::DenseSchur && options_.preferLandmarkSchur && schur) {
                            solver.linear_solver_type=::ceres::DENSE_SCHUR;
                            solver.linear_solver_ordering=std::make_shared<::ceres::ParameterBlockOrdering>();
                            for(auto key:used) if(!graph.blocks.at(key).constant)
                                solver.linear_solver_ordering->AddElementToGroup(graph.blocks.at(key).value.data(),key.kind==BlockKind::Landmark?0:1);
                        } else if (!scoped && (options_.linearSolver==BackendLinearSolver::SparseNormalCholesky ||
                            options_.linearSolver==BackendLinearSolver::DenseSchur)) {
                            if (::ceres::IsSparseLinearAlgebraLibraryTypeAvailable(::ceres::SUITE_SPARSE)) {
                                solver.linear_solver_type = ::ceres::SPARSE_NORMAL_CHOLESKY;
                                solver.sparse_linear_algebra_library_type = ::ceres::SUITE_SPARSE;
                            }
                            else if (::ceres::IsSparseLinearAlgebraLibraryTypeAvailable(::ceres::EIGEN_SPARSE)) {
                                solver.linear_solver_type = ::ceres::SPARSE_NORMAL_CHOLESKY;
                                solver.sparse_linear_algebra_library_type = ::ceres::EIGEN_SPARSE;
                            }
                            if(options_.preferLandmarkSchur && schur && solver.linear_solver_type==::ceres::SPARSE_NORMAL_CHOLESKY) {
                                solver.linear_solver_type=::ceres::SPARSE_SCHUR;
                                solver.linear_solver_ordering=std::make_shared<::ceres::ParameterBlockOrdering>();
                                for(auto key:used) if(!graph.blocks.at(key).constant)
                                    solver.linear_solver_ordering->AddElementToGroup(graph.blocks.at(key).value.data(),key.kind==BlockKind::Landmark?0:1);
                            }
                        }
                        solver.max_num_iterations = budget;
                        // All passes share Ceres-only elapsed time. The clock starts
                        // immediately before Solve, after Problem/options preparation.
                        // The minimum-iteration setting makes this a soft allowance;
                        // convergence can still finish before that minimum is reached.
                        class TimeBudget final : public ::ceres::IterationCallback {
                        public:
                            std::function<double()> elapsed;
                            double limit; int minimum;
                            ::ceres::CallbackReturnType operator()(const ::ceres::IterationSummary& iteration) override {
                                return iteration.iteration>=minimum && elapsed()>=limit
                                    ? ::ceres::SOLVER_TERMINATE_SUCCESSFULLY : ::ceres::SOLVER_CONTINUE;
                            }
                        } timer;
                        std::chrono::steady_clock::time_point solveStarted;
                        timer.elapsed=[&]() {
                            return out.ceresMs*1e-3+std::chrono::duration<double>(
                                std::chrono::steady_clock::now()-solveStarted).count();
                        };
                        timer.limit=timeLimit; timer.minimum=minimumRemaining;
                        solver.max_solver_time_in_seconds = minimumRemaining>0
                            ?std::numeric_limits<double>::max():std::max(1e-9,timeRemaining);
                        if(minimumRemaining>0) solver.callbacks.push_back(&timer);
                        solver.minimizer_progress_to_stdout = false;
                         solveStarted=std::chrono::steady_clock::now();
                         bool nativeSchur=false,hostCholesky=false;
#ifdef CGMLI_ENABLE_CUDA_ORB
                         // Rebuild the reduced layout and linearize at the accepted state on refit.
                         if(!requested.conditionOnHistory && !smallJoint && (pass==0 || nativeRefit) &&
                            requested.allowOnlineSchur && options_.visualBatchMode==VisualBatchMode::Schur) {
                             std::string reason;
                             OnlineSchurTiming timing;
                             // The final inlier correction should not inherit a
                             // pre-rejection plane Jacobian at another pose.
                             if(pass>0) nextPlanes.reset();
                             nativeSchur=solveVisualSchur(graph,*workspace,options_.visualHuberScale,budget,
                                 minimumRemaining,numThreads,timeRemaining,scoped,nextPlanes,summary,timing,reason);
                             publishPlanes=nativeSchur && !scoped;
                             nativeRefit=publishPlanes && timing.directPlanes>0;
                             hostCholesky=timing.hostCholesky;
                             if(!nativeSchur && reason.rfind("CUDA",0)==0)
                                 if(const auto* runtimeError=detail::takeVisualCudaRuntimeError()) reason+=": "+std::string(runtimeError);
                             const double attempt=std::chrono::duration<double,std::milli>(
                                 std::chrono::steady_clock::now()-solveStarted).count();
                             if(out.factorProfiled || !nativeSchur)
                                 LOG(INFO)<<"[OnlineSchur] frame="<<currentFrame.value()<<" accepted="<<nativeSchur
                                     <<" pass="<<pass<<" attempt_ms="<<attempt<<" factors="<<workspace->visualCache.batchFactors()
                                     <<" linearizations="<<timing.linearizations
                                     <<" host_downloads="<<timing.hostDownloads<<" factor_reuse="<<timing.factorReuse
                                     <<" factor_builds="<<timing.factorBuilds<<" gradient_updates="<<timing.gradientUpdates<<" refresh_rejected="<<timing.refreshRejected
                                     <<" cpu_normal_ms="<<timing.cpuNormalMs<<" gpu_launch_ms="<<timing.gpuLaunchMs
                                     <<" gpu_step_wait_ms="<<timing.gpuStepWaitMs<<" gpu_trial_ms="<<timing.gpuTrialMs
                                     <<" cpu_trial_ms="<<timing.cpuTrialMs<<" scoped="<<scoped
                                     <<" gpu_imu="<<timing.gpuImu<<" gpu_priors="<<timing.gpuPriors<<" cpu_factors="<<timing.cpuFactors
                                    <<" direct_planes="<<timing.directPlanes
                                    <<" history_plane_rows="<<timing.historyHits<<" reused_plane_rows="<<timing.reusedPlanes
                                    <<" rebuilt_plane_rows="<<timing.rebuiltPlanes
                                     <<" status_waits="<<timing.statusWaits<<" paired_steps="<<timing.pairedSteps
                                     <<" resident="<<timing.resident<<" host_cholesky="<<timing.hostCholesky
                                     <<" reason="<<(nativeSchur?"accepted":reason);
                             if(!nativeSchur && !minimumRemaining)
                                 solver.max_solver_time_in_seconds=std::max(1e-9,timeRemaining-attempt*1e-3);
                         }
#endif
                         bool motionSolved=false;
                         if(requested.conditionOnHistory && requested.allowOnlineSchur && !pass && hasLidar &&
                            visualCount && options_.linearSolver==BackendLinearSolver::DenseSchur) {
                             auto candidate=history?history->motion:nullptr;
                             detail::MotionStats stats;
                             ComputeBudget cpu(numThreads);
                             motionSolved=detail::solveMotion(graph,*workspace,currentFrame,candidate,budget,
                                 minimumRemaining,cpu.threads(),timeRemaining,summary,stats);
                             if(motionSolved) nextMotion=std::move(candidate);
                             else if(!minimumRemaining) solver.max_solver_time_in_seconds=std::max(1e-9,
                                 timeRemaining-std::chrono::duration<double>(std::chrono::steady_clock::now()-solveStarted).count());
                             if(out.factorProfiled || !motionSolved)
                                 LOG(INFO)<<"[IncrementalMotion] frame="<<currentFrame.value()<<" accepted="<<motionSolved
                                     <<" cached_visual="<<stats.carried[0]<<" cached_imu="<<stats.carried[1]
                                     <<" cached_lidar="<<stats.carried[2]<<" factorizations="<<stats.factorizations
                                     <<" backsolves="<<stats.backsolves;
                         }
                         // A refit may remove one modality. The next use checks
                         // membership and the final chart for every saved group.
                         if(!nativeSchur && !motionSolved) {
#ifdef CGMLI_ENABLE_CUDA_ORB
                             if(deferVisual) {
                                 // A missing handle never reaches Ceres. Reattach only the
                                 // surviving original costs, including on late CUDA failure.
                                 workspace->visualCache.setBatchMode(VisualBatchMode::Reference);
                                 for(auto& entry:workspace->residuals) if(!entry.second) {
                                     const auto& f=graph.factors.at(entry.first);
                                     auto* measured=profiled(f.cost.get(),0);
                                     entry.second=detail::addFactor(problem,graph,f,measured?measured:f.cost.get());
                                 }
                                 deferVisual=false;
                             }
#endif
                             if(scoped) workspace->visualCache.setBatchMode(VisualBatchMode::Reference);
                             ComputeBudget cpu(numThreads);
                             solver.num_threads=cpu.threads();
                             ::ceres::Solve(solver, &problem, &summary);
                         }
                        out.ceresMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-solveStarted).count();
                          if(!scoped && !nativeSchur && (options_.visualBatchMode==VisualBatchMode::Cuda ||
                             options_.visualBatchMode==VisualBatchMode::Hybrid || options_.visualBatchMode==VisualBatchMode::Schur) &&
                            (out.factorProfiled || workspace->visualCache.batchFailures))
                            LOG(INFO)<<"[VisualBatchSolve] frame="<<currentFrame.value()<<" pass="<<pass
                                <<" factors="<<workspace->visualCache.batchFactors()
                                <<" evaluations="<<workspace->visualCache.batchEvaluations
                                 <<" cpu_trials="<<workspace->visualCache.batchCpuTrials
                                <<" failures="<<workspace->visualCache.batchFailures
                                <<" invalid_factors="<<workspace->visualCache.batchInvalid
                                <<" jacobian_download_bytes="<<workspace->visualCache.batchJacobianBytes
                                <<" old_jacobian_download_bytes="<<workspace->visualCache.batchDenseJacobianBytes
                                <<" elapsed_ms="<<workspace->visualCache.batchMs;
                        out.ceresTimeBudgetReached=out.ceresMs*1e-3>=timeLimit;
                        ++out.passes;
                        out.linearSolverMs+=std::max(0.0,summary.linear_solver_time_in_seconds)*1000;
                        out.jacobianMs+=std::max(0.0,summary.jacobian_evaluation_time_in_seconds)*1000;
                        out.residualMs+=std::max(0.0,summary.residual_evaluation_time_in_seconds)*1000;
                        out.jacobianEvaluations+=std::max(0,summary.num_jacobian_evaluations);
                        out.residualEvaluations+=std::max(0,summary.num_residual_evaluations);
                        out.lineSearchCostMs+=std::max(0.0,summary.line_search_cost_evaluation_time_in_seconds)*1000;
                        out.lineSearchGradientMs+=std::max(0.0,summary.line_search_gradient_evaluation_time_in_seconds)*1000;
                        out.lineSearchMs+=std::max(0.0,summary.line_search_total_time_in_seconds)*1000;
                        out.parameterBlocks=summary.num_parameter_blocks; out.residualBlocks=summary.num_residual_blocks;
                         out.residualDimension=summary.num_residuals;
                         out.effectiveParameters=(scoped || requested.conditionOnHistory)?summary.num_effective_parameters_reduced:summary.num_effective_parameters;
                         out.linearSolverUsed=nativeSchur?(hostCholesky?"HYBRID_SCHUR_CHOLESKY":scoped?"GPU_DENSE_CHOLESKY":"GPU_SCHUR_CHOLESKY"):
                             ::ceres::LinearSolverTypeToString(summary.linear_solver_type_used);
                         if(motionSolved) out.linearSolverUsed="INCREMENTAL_MOTION_SPECTRAL";
                         if(nativeSchur || motionSolved) out.lineSearchInterpolation="none";
                         const bool sparse=solver.linear_solver_type==::ceres::SPARSE_NORMAL_CHOLESKY ||
                             solver.linear_solver_type==::ceres::SPARSE_SCHUR;
                         out.sparseBackend=(!nativeSchur && sparse)?
                            ::ceres::SparseLinearAlgebraLibraryTypeToString(solver.sparse_linear_algebra_library_type):"none";
                        out.visualPosePrepareMs=workspace->visualCache.posePrepareMs;
                        out.visualCameraPrepareMs=workspace->visualCache.cameraPrepareMs;
                        out.visualPairPrepareMs=workspace->visualCache.pairPrepareMs;
                        out.visualTimedAnchorPrepareMs=workspace->visualCache.timedAnchorPrepareMs;
                        out.visualSharedTimedAnchors=workspace->visualCache.sharedTimedAnchorCount();
                        out.visualCachedCameras=workspace->visualCache.cameraCount();
                        out.visualCachedPairs=workspace->visualCache.pairCount();
                        out.visualCacheRefreshes=workspace->visualCache.refreshCount();
                        if(out.factorProfiled) for(size_t i=0;i<counters.size();++i) {
                            const auto total=counters[i].totals();
                            out.factorJacobianSumMs[i]=double(total.jacobianNs)*1e-6;
                            out.factorResidualSumMs[i]=double(total.residualNs)*1e-6;
                            out.factorJacobianCalls[i]=total.jacobianCalls;
                            out.factorResidualCalls[i]=total.residualCalls;
                        }
                    }
                } // Workspace persists across refits; rollback explicitly destroys its views.
                if (!hasResidual) return rollback("no active measurements or marginalization prior");
                int usedIterations = 0;
                // Iteration zero describes initialization, not a completed LM update. Charge at
                // least one unit per pass so an immediate convergence cannot fund unlimited refits.
                for (const auto& iteration : summary.iterations) if (iteration.iteration > 0) ++usedIterations;
                // 即使 Ceres 立即收敛，完成的一轮也至少扣一个迭代额度，避免零步收敛产生无限 refit。
                // 实际 Ceres 迭代数另作报告，预算扣减量与报告量可能不同。
                remaining -= std::max(1, usedIterations); out.iterations += usedIterations;
                if (!pass) out.initialCost = summary.initial_cost;
                out.finalCost = summary.final_cost;
                // Compare costs within the same pass/factor set. After rejection, a refit's
                // objective contains different evidence, so cross-pass cost ratios are misleading.
                if (!summary.IsSolutionUsable() || !std::isfinite(summary.initial_cost) || !std::isfinite(summary.final_cost)
                    || summary.final_cost > summary.initial_cost + options_.maxRelativeCostIncrease * std::max(1.0, summary.initial_cost))
                    return rollback("Ceres rejected solution or cost increased: " + summary.BriefReport());
                for (const auto& p : graph.blocks) if (!p.second.valid(&out.message)) return rollback(out.message);
                size_t rejected = 0;
                // Remove live outliers even when there is no time to refit. Window
                // maintenance archives them BEFORE any marginalization linearization.
                ResidualStatisticsArray survivingResiduals;
                // 在图的接受数值处重新求未鲁棒化的白化残差并删除超限 live 因子。
                // 即使余量不足以 refit 也要清理这些因子；随后对清理后的图做连通性/质量验收。
                if (!gate(rejected,out.postSolveResiduals,out.postNisMs,out.lidarPostRejected,survivingResiduals)) return rollback(out.message);
                const auto postStatisticsStarted=std::chrono::steady_clock::now();
                if(!priorStatistics(out.postSolveResiduals)) return rollback("invalid optimized historical prior residual statistics");
                out.residualStatisticsValid=true;
                out.residualStatisticsMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-postStatisticsStarted).count();
                out.postRejected += rejected;
                out.unrefittedOutliers=rejected;
                if(VLOG_IS_ON(1) || rejected || out.ceresMs>200)
                    LOG(INFO)<<"[Backend][Refit] pass="<<pass<<" budget="<<budget<<" remaining="<<remaining
                        <<" post_rejected="<<rejected<<" solver="<<out.linearSolverUsed<<" sparse_backend="<<out.sparseBackend
                        <<" initial_cost="<<summary.initial_cost<<" final_cost="<<summary.final_cost;
                // 是否再拟合由外点数、求解时间、迭代与 refit 次数四者共同决定。
                // 停止后报告 unrefittedOutliers 使调用层知道清理后没有再优化，而不是将外点偷偷恢复。
                const bool iterationsEnded=remaining<=0;
                const bool refitsEnded=pass==options_.maxOutlierRefits;
                if(!rejected || out.ceresTimeBudgetReached || iterationsEnded || refitsEnded) {
                    const auto termination=out.ceresTimeBudgetReached?SolveTermination::TimeBudget:
                        iterationsEnded?SolveTermination::IterationBudget:
                        rejected && refitsEnded?SolveTermination::RefitBudget:SolveTermination::SolverFinished;
                    // Report the surviving factor set at the accepted state. This
                    // is NOT a claim that the cleaned objective has converged.
                    survivingResiduals[3]=out.postSolveResiduals[3];
                    out.postSolveResiduals=survivingResiduals;
                    return acceptCandidate(termination,summary.BriefReport()+(rejected?
                        "; accepted at solve limit after live outlier cleanup without another refit":""));
                }
            }
            return rollback("outlier refit failed");
        }

        CalibrationInformation BackendOptimizer::calibrationInformation(BackendGraph& graph, bool includePrior) const {
            CalibrationInformation out; out.includesHistoricalPrior = includePrior;
            std::vector<FactorId> factors;
            // Exclude explicit calibration priors so their chosen strength cannot manufacture
            // apparent sensor observability. The historical prior is separately opt-in; other
            // active constraints, including state priors tagged Other, remain in this report.
            for (const auto& item : graph.factors) if (item.second.participates()
                && item.second.kind != FactorKind::Calibration) factors.push_back(item.first);
            LinearizedSystem lin;
            if (!marginalizer_.linearize(graph, factors, includePrior, true, lin, out.message)) return out;
            std::vector<int> nuisance, calibration, ranges;
            // Partition every participating tangent coordinate. Even temporarily constant
            // calibration blocks contribute derivatives through Marginalizer::linearize().
            std::vector<int> reportIndices;
            for (size_t k = 0; k < lin.keys.size(); ++k) {
                const auto key = lin.keys[k]; const int o = lin.offsets[k], n = lin.sizes[k];
                if (!key.isCalibration()) {
                    if (key.kind == BlockKind::Landmark && n == 1) ranges.push_back(o);
                    else for (int j = 0; j < n; ++j) nuisance.push_back(o + j);
                    continue;
                }
                const bool pose = key.kind == BlockKind::CameraExtrinsic || key.kind == BlockKind::LidarExtrinsic;
                const int base = (key.kind == BlockKind::LidarExtrinsic || key.kind == BlockKind::LidarTimeOffset) ? 7 : 0;
                if ((pose && n != 6) || (!pose && n != 1)) { out.message = "invalid calibration dimensions"; return out; }
                for (int j = 0; j < n; ++j) {
                    calibration.push_back(o + j);
                    // Reorder [rho,theta] to [theta,rho,td] for camera first, then LiDAR.
                    // The physical translation conversion follows after elimination.
                    reportIndices.push_back(base + (pose ? (j < 3 ? 3 + j : j - 3) : 6));
                }
            }
            // Visual factors each own one inverse range. Eliminate these scalars before
            // the state solve. A coupled historical prior requires joint elimination.
            bool independentRanges = options_.landmarkFirstMarginalization;
            for (size_t i = 0; independentRanges && i < ranges.size(); ++i)
                for (size_t j = 0; j < i; ++j)
                    if (lin.H(ranges[i], ranges[j]) != 0.0) { independentRanges = false; break; }
            if (!independentRanges) nuisance.insert(nuisance.end(), ranges.begin(), ranges.end());
            const int nx = static_cast<int>(nuisance.size()), nc = static_cast<int>(calibration.size());
            if (!nc) { out.message = "no calibration Jacobians in selected measurements"; return out; }
            Eigen::MatrixXd Hxx(nx, nx), Hxc(nx, nc), Hcc(nc, nc), solved;
            for (int i = 0; i < nx; ++i) {
                for (int j = 0; j < nx; ++j) Hxx(i, j) = lin.H(nuisance[i], nuisance[j]);
                for (int j = 0; j < nc; ++j) Hxc(i, j) = lin.H(nuisance[i], calibration[j]);
            }
            for (int i = 0; i < nc; ++i) for (int j = 0; j < nc; ++j) Hcc(i, j) = lin.H(calibration[i], calibration[j]);
            if (independentRanges && !ranges.empty()) {
                Eigen::VectorXd diagonal(ranges.size());
                for (Eigen::Index i = 0; i < diagonal.size(); ++i) diagonal[i] = lin.H(ranges[i], ranges[i]);
                const double cutoff = std::max(options_.absoluteEigenThreshold,
                    options_.relativeEigenThreshold * diagonal.maxCoeff());
                Eigen::VectorXd x(nx), c(nc);
                for (Eigen::Index i = 0; i < diagonal.size(); ++i) {
                    if (diagonal[i] <= cutoff) continue;
                    const double scale = 1.0 / std::sqrt(diagonal[i]);
                    for (int j = 0; j < nx; ++j) x[j] = scale * lin.H(ranges[i], nuisance[j]);
                    for (int j = 0; j < nc; ++j) c[j] = scale * lin.H(ranges[i], calibration[j]);
                    Hxx.noalias() -= x * x.transpose();
                    Hxc.noalias() -= x * c.transpose();
                    Hcc.noalias() -= c * c.transpose();
                }
            }
            if (!marginalizer_.psdSolve(Hxx, Hxc, solved, out.message)) return out;
            // Removing nuisance-state freedom is essential: Hcc alone overstates information
            // when pose/velocity/landmark changes can explain the same measurement variation.
            const Eigen::MatrixXd conditional = Hcc - Hxc.transpose() * solved;
            for (int i = 0; i < nc; ++i) for (int j = 0; j < nc; ++j) out.conditional(reportIndices[i], reportIndices[j]) = conditional(i, j);
            Eigen::Matrix<double, 14, 14> basis = Eigen::Matrix<double, 14, 14>::Identity();
            for (const auto kind : {BlockKind::CameraExtrinsic, BlockKind::LidarExtrinsic}) {
                const auto pose = graph.blocks.find({kind, 0});
                if (pose == graph.blocks.end()) continue;
                const int base = kind == BlockKind::CameraExtrinsic ? 0 : 7;
                // Under left SE(3), dp = rho - [p]x dtheta.
                basis.block<3, 3>(base + 3, base) = skew(blockPose(pose->second).r());
            }
            out.conditional = (basis.transpose() * out.conditional * basis).eval();
            out.conditional = (0.5 * (out.conditional + out.conditional.transpose())).eval();
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 14, 14>> eig(out.conditional);
            if (eig.info() != Eigen::Success || !out.conditional.allFinite()) { out.message = "conditional calibration eigensolve failed"; return out; }
            const double cutoff = std::max(options_.absoluteEigenThreshold,
                options_.relativeEigenThreshold * std::max(0.0, eig.eigenvalues().maxCoeff()));
            if (eig.eigenvalues().minCoeff() < -10.0 * cutoff) { out.message = "conditional calibration information is indefinite"; return out; }
            out.eigenvalues = eig.eigenvalues().cwiseMax(0.0);
            // Clamp only tolerated negative roundoff; significant indefiniteness was rejected.
            out.conditional = eig.eigenvectors() * out.eigenvalues.asDiagonal() * eig.eigenvectors().transpose();
            out.success = true; return out;
        }
    }
}
