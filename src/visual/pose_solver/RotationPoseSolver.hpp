/*
 * 中文阅读导引：
 * 仅旋转位姿接口，输出 T_S1S2 的旋转且平移为零，内点按方向夹角判定。
 * 调用方合成世界种子时需要保留已有预测平移，不能据本结果重置机体位置。
 */
#pragma once
#include "RelativeSolveBudget.hpp"
#include <visual/pose_solver/PoseSolverTypes.hpp>
namespace cgmli { namespace pose_solver {
/// Direction-only consensus for low-parallax/infinite-depth tracks. Ray origins are
/// deliberately ignored: success establishes a rotation, never metric translation.
/// Uses Wahba SVD hypotheses and the same PoseLib LO-RANSAC/LM adapter as other solvers.
class RotationPoseSolver {
public:
    explicit RotationPoseSolver(const PoseSolverOptions& options = {}) : options_(options) {}
    PoseSolverResult solve(const RelativePoseCorrespondences& correspondences,
        const kinematics::Transformation* initialT_S1S2 = nullptr) const;
    PoseSolverResult solve(const RelativePoseCorrespondences& correspondences,
        const kinematics::Transformation* initialT_S1S2, const RelativeSolveBudget* budget) const;
private:
    PoseSolverOptions options_;
};
} }
