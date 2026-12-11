#pragma once
#include "RelativeSolveBudget.hpp"
#include <PoseLib/camera_pose.h>
#include <PoseLib/robust/ransac_impl.h>
#include <algorithm>
namespace cgmli { namespace pose_solver { namespace detail {
/// Use the same PoseLib score and adaptive-confidence update in both modes.
/// The real-time path checks the clock before launches and before scoring a
/// completed sample. In-progress minimal kernels cannot be preempted.
template<class Estimator>
poselib::RansacStats runBudgetedRansac(Estimator& estimator, const poselib::RansacOptions& options,
    poselib::CameraPose* best, const RelativeSolveBudget& budget, std::size_t minimumInliers,
    bool generalizedSixPoint) {
    poselib::RansacStats stats;
    stats.num_inliers=0;
    stats.model_score=std::numeric_limits<double>::max();
    poselib::RansacState state;
    state.dynamic_max_iter=options.max_iterations;
    state.log_prob_missing_model=std::log(1.0-options.success_prob);
    if (options.score_initial_model && !budget.expired())
        poselib::score_models(estimator,{*best},options,state,stats,best);
    constexpr std::size_t emptyDrawLimit=32, stagnantDrawLimit=48;
    std::size_t emptyDraws=0, stagnantDraws=0;
    bool hadCandidates=false;
    std::vector<poselib::CameraPose> models;
    while (stats.iterations<options.max_iterations) {
        if (budget.expired()) break;
        if (stats.iterations>options.min_iterations && stats.iterations>state.dynamic_max_iter) break;
        models.clear();
        estimator.generate_models(&models);
        ++stats.iterations;
        if (budget.expired()) break;
        const auto previousScore=stats.model_score;
        const auto previousInliers=stats.num_inliers;
        poselib::score_models(estimator,models,options,state,stats,best);
        if (generalizedSixPoint && budget.recovery) {
            if (models.empty()) ++emptyDraws;
            else { emptyDraws=0; hadCandidates=true; }
            if (stats.model_score<previousScore || stats.num_inliers>previousInliers) stagnantDraws=0;
            else ++stagnantDraws;
            const bool weak=stats.num_inliers<minimumInliers &&
                double(stats.num_inliers)<0.45*double(estimator.num_data);
            if (weak && emptyDraws>=emptyDrawLimit) {
                if (stats.model_score==std::numeric_limits<double>::max()) return stats;
                break;
            }
            if (weak && hadCandidates && stagnantDraws>=stagnantDrawLimit) break;
        }
    }
    if (budget.expired()) return stats;
// Match PoseLib 2.0.5's final refinement and score bookkeeping.
    auto refined=*best;
    estimator.refine_model(&refined);
    ++stats.refinements;
    if (budget.expired()) return stats;
    std::size_t inliers=0;
    const double score=estimator.score_model(refined,&inliers);
    if (score<stats.model_score) { *best=refined; stats.num_inliers=inliers; }
    return stats;
}
} } }
