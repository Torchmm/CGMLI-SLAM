/*
 * 中文阅读导引：BackendProblem.hpp
 * 优化与边缘化共用的 Ceres 桥接层，集中处理块注册、共享对象所有权、先验注册和评估缓存。
 * 图持有数值及 cost/loss/manifold，临时 Problem 仅借用；Problem 存活期间不得改变参数缓冲区地址。
 * 非线性求解可尊重 constant，边缘化仍保留这些变量的导数；历史先验不再次套鲁棒核。
 */
#pragma once
// Internal Ceres bridge shared by nonlinear optimization and marginalization.
#include "MarginalizationPrior.hpp"
#include "WindowVisualFactor.hpp"
#include <ceres/ceres.h>
#include <ceres/product_manifold.h>
#include <atomic>
#include <chrono>
#include <thread>
#include <stdexcept>

namespace cgmli {
    namespace backend {
        namespace detail {
            struct EvaluationCounters {
                struct Totals { uint64_t jacobianNs=0,residualNs=0,jacobianCalls=0,residualCalls=0; };
                struct alignas(64) Slot {
                    std::atomic<uint64_t> jacobianNs{0},residualNs{0},jacobianCalls{0},residualCalls{0};
                };
                // Workers usually hit different cache lines. The former single
                // category-wide atomic counter serialized thousands of tiny factors.
                std::array<Slot,64> slots;
                void record(bool derivative,uint64_t ns) {
                    thread_local const size_t stripe=std::hash<std::thread::id>{}(std::this_thread::get_id())%64;
                    auto& s=slots[stripe];
                    (derivative?s.jacobianNs:s.residualNs).fetch_add(ns,std::memory_order_relaxed);
                    (derivative?s.jacobianCalls:s.residualCalls).fetch_add(1,std::memory_order_relaxed);
                }
                Totals totals() const {
                    Totals result;
                    for(const auto& s:slots) {
                        result.jacobianNs+=s.jacobianNs.load(std::memory_order_relaxed);
                        result.residualNs+=s.residualNs.load(std::memory_order_relaxed);
                        result.jacobianCalls+=s.jacobianCalls.load(std::memory_order_relaxed);
                        result.residualCalls+=s.residualCalls.load(std::memory_order_relaxed);
                    }
                    return result;
                }
                void reset() {
                    for(auto& s:slots) {
                        s.jacobianNs.store(0,std::memory_order_relaxed);
                        s.residualNs.store(0,std::memory_order_relaxed);
                        s.jacobianCalls.store(0,std::memory_order_relaxed);
                        s.residualCalls.store(0,std::memory_order_relaxed);
                    }
                }
            };
            // Per-solve adapter, never installed in the graph or a checkpoint.
            // Cost ownership/whitening and all Jacobian requests pass through.
            class ProfiledCost final : public ::ceres::CostFunction {
            public:
                ProfiledCost(const ::ceres::CostFunction* cost,EvaluationCounters& counters):cost_(cost),counters_(counters) {
                    set_num_residuals(cost->num_residuals()); *mutable_parameter_block_sizes()=cost->parameter_block_sizes();
                }
                bool Evaluate(double const* const* p,double* r,double** J) const override {
                    bool derivative=false;
                    if(J) for(size_t i=0;i<parameter_block_sizes().size();++i) derivative=derivative || J[i]!=nullptr;
                    const auto start=std::chrono::steady_clock::now(); const bool ok=cost_->Evaluate(p,r,J);
                    const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
                    counters_.record(derivative,uint64_t(ns));
                    return ok;
                }
            private:
                const ::ceres::CostFunction* cost_; EvaluationCounters& counters_;
            };
            // 成本函数、鲁棒核和流形由图/共享指针拥有，临时 Problem 不取得删除责任。
            // 这使事务副本和多次求解可共享不可变测量对象，避免 Problem 析构破坏另一图的引用。
            inline ::ceres::Problem::Options problemOptions() {
                // Graph records/shared_ptrs own these objects across solves and checkpoints. Default
                // Ceres ownership would delete shared costs/manifolds when a temporary Problem dies.
                ::ceres::Problem::Options o;
                o.cost_function_ownership = ::ceres::DO_NOT_TAKE_OWNERSHIP;
                o.loss_function_ownership = ::ceres::DO_NOT_TAKE_OWNERSHIP;
                o.manifold_ownership = ::ceres::DO_NOT_TAKE_OWNERSHIP;
                return o;
            }
            inline void addBlock(::ceres::Problem& problem, ParameterBlock& p, bool honorConstant) {
                // Nonlinear solving honors temporary freezing. Marginalization/observability call
                // with false to retain the complete variable dependence, including calibration.
                // p.value must remain at the same address until this Problem is destroyed.
                problem.AddParameterBlock(p.value.data(), static_cast<int>(p.value.size()), p.manifold.get());
                if (honorConstant && p.constant) problem.SetParameterBlockConstant(p.value.data());
                for (int i = 0; i < p.lower.size(); ++i) problem.SetParameterLowerBound(p.value.data(), i, p.lower[i]);
                for (int i = 0; i < p.upper.size(); ++i) problem.SetParameterUpperBound(p.value.data(), i, p.upper[i]);
            }
            inline ::ceres::ResidualBlockId addFactor(::ceres::Problem& problem, BackendGraph& graph, const FactorRecord& f,::ceres::CostFunction* profiled=nullptr) {
                if(!f.participates()) throw std::invalid_argument("ineligible factor passed to Ceres");
                // Resolve by stable logical keys immediately before constructing the borrowed view.
                // The order is the factor factory's ambient parameter order, not map iteration order.
                if (f.keys.size() <= 8) {
                    std::array<double*, 8> p;
                    for (size_t i = 0; i < f.keys.size(); ++i) p[i] = graph.blocks.at(f.keys[i]).value.data();
                    return problem.AddResidualBlock(profiled?profiled:f.cost.get(), f.loss.get(), p.data(), static_cast<int>(f.keys.size()));
                }
                std::vector<double*> p; p.reserve(f.keys.size());
                for (const auto& k : f.keys) p.push_back(graph.blocks.at(k).value.data());
                return problem.AddResidualBlock(profiled?profiled:f.cost.get(), f.loss.get(), p);
            }
            inline ::ceres::ResidualBlockId addPrior(::ceres::Problem& problem, BackendGraph& graph,::ceres::CostFunction* profiled=nullptr) {
                // This cost already represents historical robustified/whitened information.
                // Applying a new robust loss would alter previously accepted evidence a second time.
                if (!graph.prior) return nullptr;
                std::vector<double*> p;
                for (const auto& k : graph.prior->keys()) p.push_back(graph.blocks.at(k).value.data());
                return problem.AddResidualBlock(profiled?profiled:graph.prior.get(), nullptr, p);
            }
            // 成员销毁按声明逆序执行：problem 先于适配器、缓存与计数器析构，
            // 保证 Ceres 仍借用的对象不会先释放；整个工作区不能比图参数缓冲区活得更久。
            struct SolveWorkspace {
                std::array<EvaluationCounters,5> counters;
                VisualEvaluationCache visualCache;
                std::vector<std::unique_ptr<::ceres::CostFunction>> adapters;
                using RigRotationManifold = ::ceres::ProductManifold<::ceres::SubsetManifold, LeftSO3Manifold>;
                std::unique_ptr<RigRotationManifold> rigRotationManifold;
                std::unique_ptr<::ceres::SubsetManifold> velocityManifold;
                // Problem dies before its borrowed adapters/counters.
                std::unique_ptr<::ceres::Problem> problem;
                SolveWorkspace() {
                    auto options=problemOptions(); options.evaluation_callback=&visualCache;
                    problem=std::make_unique<::ceres::Problem>(options);
                }
                std::map<FactorId,::ceres::ResidualBlockId> residuals;
                ::ceres::ResidualBlockId priorResidual=nullptr;
                std::set<BlockKey> used;
                bool built=false,schur=false,hasPrior=false;
            };
        }
    }
}
