/*
 * 中文阅读导引：
 * 绝对位姿接口：从世界有限点与广义半射线估计参考系到世界的 T_WS，可给初始假设供 RANSAC 评分。
 * 结果 inliers 是原始 correspondence 下标；只有 success 时 pose 有效，阈值与残差单位为弧度。
 */

#pragma once
#include <visual/pose_solver/PoseSolverTypes.hpp>

namespace cgmli {
    namespace pose_solver {
        /// PoseLib GP3P + generic LO-RANSAC + spherical multi-inlier LM refinement.
        class AbsolutePoseSolver {
        public:
            explicit AbsolutePoseSolver(const PoseSolverOptions& options = {}) : options_(options) {}
            /// At least 3 non-collinear world points. Planar points are supported by GP3P.
            /// initialT_WS is a scored hypothesis, NOT an IMU gate or optimization constraint.
            /// Invalid/non-finite observations reject the request; no hidden data reordering.
            PoseSolverResult solve(const AbsolutePoseCorrespondences& correspondences,
                const kinematics::Transformation* initialT_WS = nullptr, bool verifyPrediction = false) const;
        private:
            PoseSolverOptions options_;
        };
    }
}
