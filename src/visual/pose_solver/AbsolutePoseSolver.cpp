/*
 * 中文阅读导引：
 * 绝对广义位姿求解：三点最小样本按相机中心是否重合选择 P3P 或 GP3P，PoseLib 负责 LO-RANSAC 调度。
 * 输入世界点与参考系半射线；内部模型是 T_SW，公开结果取逆为 T_WS。输入实时 T_BC 时 S 实际为后端 B。
 * 评分是正半射线上的角度 MSAC，局部优化使用球面 log 残差，成功还需最终内点数与六维可观测秩验收。
 */

#include <visual/pose_solver/AbsolutePoseSolver.hpp>
#include "PoseEstimatorAdapter.hpp"
#include <PoseLib/solvers/gp3p.h>
#include <PoseLib/solvers/p3p.h>
#include <PoseLib/robust/ransac_impl.h>

namespace cgmli {
    namespace pose_solver {
        namespace {
            class AbsolutePoseEstimator final : public detail::PoseEstimatorAdapter {
            public:
                AbsolutePoseEstimator(const AbsolutePoseCorrespondences& data, const PoseSolverOptions& options)
                    : PoseEstimatorAdapter(data.size(), 3, 3, options), data_(data),tangentThreshold_(std::tan(options.angularThreshold)) {
                }

                // 三点先中心化数值坐标并排除共线世界点；同中心样本即使来自多相机 rig，也应走中心 P3P。
                void generate_models(std::vector<poselib::CameraPose>* models) {
                    detail::ScopedPoseTimer timer(timing_.generationMs);
                    const auto& sample = drawMinimalSample();
                    auto& origins=origins_; auto& bearings=bearings_; auto& points=points_;
                    Eigen::Vector3d pointMean = Eigen::Vector3d::Zero(), originMean = Eigen::Vector3d::Zero();
                    for (std::size_t k = 0; k < 3; ++k) {
                        const auto& m = data_[sample[k]];
                        origins[k] = m.ray_S.origin; bearings[k] = m.ray_S.direction; points[k] = m.point_W;
                        pointMean += points[k] / 3.0; originMean += origins[k] / 3.0;
                    }
                    const Eigen::Vector3d edge1 = points[1] - points[0], edge2 = points[2] - points[0];
                    const double length1 = edge1.stableNorm(), length2 = edge2.stableNorm();
                    if (!std::isfinite(length1) || !std::isfinite(length2) || length1 < 1e-12 || length2 < 1e-12 ||
                        (edge1 / length1).cross(edge2 / length2).norm() <= options_.rankTolerance) return;
                    // 相机中心也作中心化；central 依据三条样本原点在容差内重合，整套 rig 非中心不代表每个样本都非中心。
                    bool central = true;
                    for (std::size_t k = 0; k < 3; ++k) {
                        central = central && (origins[k] - originMean).norm() <= options_.originTolerance;
                        origins[k] -= originMean; points[k] -= pointMean;
                    }
                    auto& candidates=candidates_; candidates.clear();
                    // A same-camera minimal sample is central even in a noncentral rig. P3P
                    // avoids feeding a degenerate generalized polynomial system to GP3P.
                    if (central) poselib::p3p(bearings, points, &candidates);
                    else poselib::gp3p(origins, bearings, points, &candidates);
                    for (auto candidate : candidates) {
                        if (!detail::validModel(candidate)) continue;
                        // 将最小求解器中心化坐标的平移恢复到原始世界/参考系，旋转保持不变。
                        candidate.t += originMean - candidate.rotate(pointMean);
                        if (!detail::validModel(candidate)) continue;
                        models->push_back(candidate); ++generatedModels;
                    }
                }

            protected:
                // 预测点先减去该射线相机中心，沿方向的有符号距离必须为正。
                // 越过角阈值的候选用 cross/dot 与 tan 阈值快速拒绝，保留者仍按精确 atan2 评分。
                double angularError(const detail::Pose& pose, std::size_t index) const override {
                    const auto& m = data_[index];
                    const Eigen::Vector3d predicted = pose.C() * m.point_W + pose.r() - m.ray_S.origin;
                    if (!predicted.allFinite() || predicted.dot(m.ray_S.direction) <= options_.minRayDepth)
                        return std::numeric_limits<double>::infinity();
                    // atan2(|p x b|,p.b) is homogeneous in |p|. Reject capped
                    // MSAC outliers without normalization or atan2; retain the
                    // exact angular score for every admitted correspondence.
                    const double dot=predicted.dot(m.ray_S.direction);
                    const double sine=predicted.cross(m.ray_S.direction).stableNorm();
                    if(!std::isfinite(sine) || sine>=dot*tangentThreshold_)
                        return std::numeric_limits<double>::infinity();
                    return std::atan2(sine,dot);
                }
                bool hasAnalyticLinearization() const override { return options_.analyticAbsoluteJacobians; }
                // 球面 log 导数链到预测点：平移列直接为 D，旋转列为 -D*[R*p_W]x。
                // 这里平移直接相加，不随旋转增量转动，因此不能套用后端完整左 SE3 的平移耦合项。
                bool linearizeMatch(const detail::Pose& pose,std::size_t index,Eigen::VectorXd& r,Eigen::MatrixXd& j) const override {
                    const auto& m=data_[index]; const Eigen::Vector3d rotated=pose.C()*m.point_W;
                    const Eigen::Vector3d predicted=rotated+pose.r()-m.ray_S.origin;
                    if(predicted.dot(m.ray_S.direction)<=options_.minRayDepth) return false;
                    Eigen::Vector3d angular; Eigen::Matrix3d D;
                    if(!detail::sphericalLinearization(predicted,m.ray_S.direction,angular,D)) return false;
                    r=angular; j.resize(3,6); j.leftCols<3>()=D;
                    // Transformation::oplus adds t directly; it does NOT rotate t.
                    // This chart differs from the backend's full left-SE3 manifold.
                    j.rightCols<3>()=-D*detail::crossMatrix(rotated); return j.allFinite();
                }
                bool residualForMatch(const detail::Pose& pose, std::size_t index, Eigen::VectorXd& residual) const override {
                    const auto& m = data_[index];
                    const Eigen::Vector3d predicted = pose.C() * m.point_W + pose.r() - m.ray_S.origin;
                    if (predicted.dot(m.ray_S.direction) <= options_.minRayDepth) return false;
                    Eigen::Vector3d angular;
                    if (!detail::sphericalResidual(predicted, m.ray_S.direction, angular)) return false;
                    residual = angular; return true;
                }
            private:
                const AbsolutePoseCorrespondences& data_;
                const double tangentThreshold_;
                std::vector<Eigen::Vector3d> origins_=std::vector<Eigen::Vector3d>(3),
                    bearings_=std::vector<Eigen::Vector3d>(3),points_=std::vector<Eigen::Vector3d>(3);
                std::vector<poselib::CameraPose> candidates_;
            };
        }

        // 拷贝并归一射线，保证不改调用者输入；PoseLib 内部世界到参考系模型最后取逆发布。
        PoseSolverResult AbsolutePoseSolver::solve(const AbsolutePoseCorrespondences& correspondences,
            const kinematics::Transformation* initialT_WS,bool verifyPrediction) const {
            PoseSolverResult result;
            if (!detail::validOptions(options_) || (initialT_WS && !detail::validPose(*initialT_WS))) return result;
            // 求解器归一化的是副本，不重排对应；inliers 原下标因此仍能安全映回调用方 observations。
            auto data = correspondences;
            for (auto& m : data)
                if (!m.point_W.allFinite() || !detail::normalizeRay(m.ray_S)) return result;
            if (data.size() < std::max<std::size_t>(3, options_.minInliers)) {
                result.status = SolverStatus::InsufficientCorrespondences; return result;
            }
            AbsolutePoseEstimator estimator(data, options_);
            poselib::CameraPose best;
            auto ransacOptions = options_.ransac;
            ransacOptions.score_initial_model = initialT_WS != nullptr;
            // GP3P uses p_S = R_SW * p_W + t_SW. The project API returns T_WS.
            if (initialT_WS) best = detail::toPoseLib(initialT_WS->inverse());
            if(verifyPrediction && initialT_WS) {
                result=estimator.verifyPrediction(best,6,true);
                if(result.success()) {
                    result.pose=result.pose.inverse();
                    return result;
                }
            }
            const auto stats = poselib::ransac<AbsolutePoseEstimator>(estimator, ransacOptions, &best);
            // 最终按六维可观测性验收并标记绝对位姿尺度可观测；finish 返回前不会暴露无效候选。
            result = estimator.finish(best, stats, 6, true);
            if (result.success()) result.pose = result.pose.inverse();
            return result;
        }
    }
}
