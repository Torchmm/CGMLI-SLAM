/*
 * 中文阅读导引：
 * 相对位姿求解声明，输入射线分别属于 S1/S2，输出把 S2 点送到 S1 的 T_S1S2。
 * translationScaleObservable 指示是否可用于米制平移；中央相机五点解不能单独提供尺度。
 */
#pragma once
#include "RelativeSolveBudget.hpp"
#include <visual/pose_solver/PoseSolverTypes.hpp>
namespace cgmli {
    namespace pose_solver {
/// PoseLib generalized six-point + generic LO-RANSAC + spherical LM refinement.
        class RelativePoseSolver {
        public:
            // Initialize the parallel polynomial path before the first timed frame.
            static void prepareGeneralized();
            explicit RelativePoseSolver(const PoseSolverOptions& options = {}) : options_(options) {}
            PoseSolverResult solve(const RelativePoseCorrespondences& correspondences,
                const kinematics::Transformation* initialT_S1S2 = nullptr) const;
            PoseSolverResult solve(const RelativePoseCorrespondences& correspondences,
                const kinematics::Transformation* initialT_S1S2, const RelativeSolveBudget* budget) const;
        private:
            PoseSolverOptions options_;
        };
    }
}
