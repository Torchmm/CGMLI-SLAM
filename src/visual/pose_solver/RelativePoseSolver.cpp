/*
 * 中文阅读导引：
 * 两束广义射线的相对位姿：单相机中心对走中心五点法，否则走广义六点法，输出 T_S1S2。
 * 中心情形基线被归一为单位长度，仅方向可观测；非中心模型依赖已知相机中心基线提供尺度，并跳过退化的单中心最小样本。
 * 每条匹配由两半射线最近点中点计算双视角误差，要求正距离与最小视差；纯旋转应交给 RotationPoseSolver。
 * 中心解需五维秩，广义解需六维秩；上层不能把中心单位基线直接作为一米机体运动。
 */
#include <visual/pose_solver/RelativePoseSolver.hpp>
#include "PoseEstimatorAdapter.hpp"
#include "BudgetedRansac.hpp"
#include <PoseLib/solvers/gen_relpose_6pt.h>
#include <PoseLib/solvers/relpose_5pt.h>
#include <PoseLib/robust/ransac_impl.h>
namespace cgmli {
    namespace pose_solver {
        namespace {
// 是否中心由整批两侧原点各自重合决定，与相机数量本身无直接等价关系。
            bool singleCentrePair(const RelativePoseCorrespondences& data, double tolerance) {
                if (data.empty()) return false;
                for (const auto& m : data)
                    if ((m.ray_S1.origin - data.front().ray_S1.origin).norm() > tolerance ||
                        (m.ray_S2.origin - data.front().ray_S2.origin).norm() > tolerance) return false;
                return true;
            }
            struct RayIntersection {
                EIGEN_MAKE_ALIGNED_OPERATOR_NEW
                    Eigen::Vector3d predicted1, predicted2;
            };
            class RelativePoseEstimator final : public detail::PoseEstimatorAdapter {
            public:
                RelativePoseEstimator(const RelativePoseCorrespondences& data, const PoseSolverOptions& options,
                    bool central, const RelativeSolveBudget* budget)
                    : PoseEstimatorAdapter(data.size(), central ? 5 : 6, 6, options), data_(data), central_(central),
                    centre1_(data.front().ray_S1.origin), centre2_(data.front().ray_S2.origin), budget_(budget),
                    sinMinParallaxSq_(std::pow(std::sin(options.minParallax), 2)),
                    tanThreshold_(options.angularThreshold < 1.5 ? std::tan(options.angularThreshold) : 1e9) {
                    origins1_.resize(sample_sz); origins2_.resize(sample_sz);
                    bearings1_.resize(sample_sz); bearings2_.resize(sample_sz);
                    candidates_.reserve(16);
                }
                void refine_model(poselib::CameraPose* model) const {
                    PoseEstimatorAdapter::refine_model(model,budget_ ? &budget_->deadline : nullptr);
                }
// 每次最小样本取两侧射线中心和方向，中心情况五点、非中心六点。
// 非中心整批中抽到单中心相机对样本时直接跳过，该次尝试仍计入 PoseLib 停止预算。
                void generate_models(std::vector<poselib::CameraPose>* models) {
                    detail::ScopedPoseTimer timer(timing_.generationMs);
                    const auto& sample = drawMinimalSample();
                    bool sampleCentral = true;
                    for (std::size_t k = 0; k < sample_sz; ++k) {
                        const auto& m = data_[sample[k]];
                        origins1_[k] = m.ray_S1.origin; origins2_[k] = m.ray_S2.origin;
                        bearings1_[k] = m.ray_S1.direction; bearings2_[k] = m.ray_S2.direction;
                        sampleCentral = sampleCentral && (origins1_[k] - origins1_[0]).norm() <= options_.originTolerance &&
                            (origins2_[k] - origins2_[0]).norm() <= options_.originTolerance;
                    }
                    candidates_.clear();
                    if (central_) {
// 中心五点求解的输入顺序反转，使结果方向符合项目 T_S1S2，而不是默认的第一视图到第二视图。
                        poselib::relpose_5pt(bearings2_, bearings1_, &candidates_);
                    }
                    else {
// A single camera pair cannot determine metric scale. Skip this minimal
// sample; PoseLib still counts the attempt in its own stopping schedule.
                        if (sampleCentral) return;
// PoseLib solves input 1 -> input 2. Swap the arrays to obtain T_S1S2.
                        poselib::gen_relpose_6pt(origins2_, bearings2_, origins1_, bearings1_, &candidates_);
                    }
                    for (auto candidate : candidates_) {
                        if (!detail::validModel(candidate)) continue;
                        if (central_) {
                            const double norm = candidate.t.stableNorm();
                            if (!std::isfinite(norm) || norm < 1e-12) continue;
// 五点的平移长度不可观测，先单位化相机中心基线，再加回两参考系的相机中心偏移。
// 因此返回机体平移范数不一定为 1，但相机中心之间的基线仍只是一种尺度规范。
                            const Eigen::Vector3d baseline = candidate.t / norm;
                            candidate.t = centre1_ - candidate.rotate(centre2_) + baseline;
                            if (!detail::validModel(candidate)) continue;
                        }
                        const auto pose = detail::fromPoseLib(candidate);
// 每个最小样本都必须通过双半射线正距离和视差检查后，模型才加入 RANSAC 候选池。
                        bool cheiral = true;
                        for (auto i : sample) {
                            RayIntersection intersection;
                            if (!intersect(pose, i, intersection)) { cheiral = false; break; }
                        }
                        if (!cheiral) continue;
                        models->push_back(candidate); ++generatedModels;
                    }
                }
                bool normalizeCentralPose(detail::Pose& pose) const { return constrain(pose); }
            protected:
// 两射线转换到 S1 后解最近点的正距离，再以中点评估两侧角残差；视差不足或负距离都不能提供有限点约束。
                bool intersect(const detail::Pose& pose, std::size_t index, RayIntersection& output) const {
                    const auto& m = data_[index];
                    const Eigen::Vector3d a = m.ray_S1.direction, b = pose.C() * m.ray_S2.direction;
                    const Eigen::Vector3d baseline = pose.C() * m.ray_S2.origin + pose.r() - m.ray_S1.origin;
                    if (!baseline.allFinite()) return false;
                    const double cosine = std::clamp(a.dot(b), -1.0, 1.0);
                    const double denominator = a.cross(b).squaredNorm();
                    if (!std::isfinite(denominator) || denominator < sinMinParallaxSq_) return false;
                    const double depth1 = (a.dot(baseline) - cosine * b.dot(baseline)) / denominator;
                    const double depth2 = (cosine * a.dot(baseline) - b.dot(baseline)) / denominator;
                    if (!std::isfinite(depth1) || !std::isfinite(depth2) ||
                        depth1 <= options_.minRayDepth || depth2 <= options_.minRayDepth) return false;
                    const Eigen::Vector3d midpoint = 0.5 * (depth1 * a + baseline + depth2 * b);
                    output.predicted1 = midpoint;
                    output.predicted2 = pose.C().transpose() * (midpoint - baseline);
                    return output.predicted1.allFinite() && output.predicted2.allFinite() &&
                        output.predicted1.stableNorm() > 1e-12 && output.predicted2.stableNorm() > 1e-12;
                }
// 把两侧中点预测方向分别与实测 bearing 比角，取较大值评分，确保两侧均在阈值内。
                double angularError(const detail::Pose& pose, std::size_t index) const override {
                    RayIntersection intersection;
                    if (!intersect(pose, index, intersection)) return std::numeric_limits<double>::infinity();
                    const auto& m = data_[index];
                    const double d1 = intersection.predicted1.dot(m.ray_S1.direction);
                    if (options_.angularThreshold < 1.5 && (d1 <= 0.0 || intersection.predicted1.cross(m.ray_S1.direction).squaredNorm() > d1 * d1 * tanThreshold_ * tanThreshold_))
                        return std::numeric_limits<double>::infinity();
                    const double d2 = intersection.predicted2.dot(m.ray_S2.direction);
                    if (options_.angularThreshold < 1.5 && (d2 <= 0.0 || intersection.predicted2.cross(m.ray_S2.direction).squaredNorm() > d2 * d2 * tanThreshold_ * tanThreshold_))
                        return std::numeric_limits<double>::infinity();
// Both observations must satisfy the threshold, including wide-angle rays.
                    return std::max(detail::angle(intersection.predicted1.normalized(), m.ray_S1.direction),
                        detail::angle(intersection.predicted2.normalized(), m.ray_S2.direction));
                }
// 局部优化对一条对应拼接两个三维球面切向 log；各块实际各有两维自由度，无需转成针孔像平面。
                bool residualForMatch(const detail::Pose& pose, std::size_t index, Eigen::VectorXd& residual) const override {
                    RayIntersection intersection;
                    if (!intersect(pose, index, intersection)) return false;
                    Eigen::Vector3d r1, r2;
                    if (!detail::sphericalResidual(intersection.predicted1, data_[index].ray_S1.direction, r1) ||
                        !detail::sphericalResidual(intersection.predicted2, data_[index].ray_S2.direction, r2)) return false;
                    residual.resize(6); residual.head<3>() = r1; residual.tail<3>() = r2;
                    return true;
                }
// 中心解每次优化步后重新把相机中心基线归一化，固定不可观测尺度；广义非中心解不施加这个约束。
                bool constrain(detail::Pose& pose) const override {
                    if (!central_) return true;
                    const Eigen::Vector3d baseline = pose.r() + pose.C() * centre2_ - centre1_;
                    const double norm = baseline.stableNorm();
                    if (!baseline.allFinite() || !std::isfinite(norm) || norm < 1e-12) return false;
                    const Eigen::Vector3d translation = centre1_ - pose.C() * centre2_ + baseline / norm;
                    const Eigen::Quaterniond rotation(pose.q());
                    pose.set(translation, rotation); return true;
                }
            private:
                const RelativePoseCorrespondences& data_;
                bool central_;
                Eigen::Vector3d centre1_, centre2_;
                const RelativeSolveBudget* budget_;
                double sinMinParallaxSq_;
                double tanThreshold_;
                mutable std::vector<Eigen::Vector3d> origins1_, origins2_, bearings1_, bearings2_;
                mutable std::vector<poselib::CameraPose> candidates_;
            };
        }
        PoseSolverResult RelativePoseSolver::solve(const RelativePoseCorrespondences& correspondences,
            const kinematics::Transformation* initialT_S1S2) const {
            return solve(correspondences,initialT_S1S2,nullptr);
        }
        PoseSolverResult RelativePoseSolver::solve(const RelativePoseCorrespondences& correspondences,
            const kinematics::Transformation* initialT_S1S2, const RelativeSolveBudget* budget) const {
            PoseSolverResult result;
            if (!detail::validOptions(options_) || (initialT_S1S2 && !detail::validPose(*initialT_S1S2))) return result;
            auto data = correspondences;
            for (auto& m : data)
                if (!detail::normalizeRay(m.ray_S1) || !detail::normalizeRay(m.ray_S2)) return result;
// 整批相机中心对决定样本大小和最终需要的秩：中心要求五维，广义要求六维。
            const bool central = singleCentrePair(data, options_.originTolerance);
            const std::size_t sampleSize = central ? 5 : 6;
            if (data.size() < std::max(sampleSize, options_.minInliers)) {
                result.status = SolverStatus::InsufficientCorrespondences; return result;
            }
            RelativePoseEstimator estimator(data, options_, central,budget);
            poselib::CameraPose best;
            auto ransacOptions = options_.ransac;
            ransacOptions.score_initial_model = initialT_S1S2 != nullptr;
            if (initialT_S1S2) {
                detail::Pose prior(*initialT_S1S2);
// 初始预测基线为零时无法单位化中心平移，只取消初始模型评分，仍继续五点随机求解。
                if (!estimator.normalizeCentralPose(prior)) {
// A zero-baseline IMU prior cannot seed central translation, but RANSAC
// can still find a valid five-point hypothesis without that prior.
                    ransacOptions.score_initial_model = false;
                }
                else best = detail::toPoseLib(prior);
            }
            const auto stats = budget
                ? detail::runBudgetedRansac(estimator,ransacOptions,&best,*budget,
                    std::max(sampleSize,options_.minInliers),!central)
                : poselib::ransac<RelativePoseEstimator>(estimator,ransacOptions,&best);
// 中心输出 translationScaleObservable=false；广义输出 true 的前提还包含最终可观测秩验收成功。
            return estimator.finish(best, stats, central ? 5 : 6, !central);
        }
    }
}
