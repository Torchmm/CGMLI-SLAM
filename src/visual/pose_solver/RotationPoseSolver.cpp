/*
 * 中文阅读导引：
 * 纯旋转鲁棒求解：三对方向构造 Wahba 协方差并以 SVD 求 SO(3)，行列式修正排除反射。
 * 只比较方向，忽略射线原点，平移始终约束为零；球面 log 局部优化与可观测性仅要求三维旋转秩。
 * 该结果供低视差/旋转主导初始化使用，不携带平移尺度证据。
 */
#include <visual/pose_solver/RotationPoseSolver.hpp>
#include "PoseEstimatorAdapter.hpp"
#include "BudgetedRansac.hpp"
#include <PoseLib/robust/ransac_impl.h>
#include <Eigen/LU>
namespace cgmli { namespace pose_solver {
namespace {
class RotationEstimator final : public detail::PoseEstimatorAdapter {
public:
    RotationEstimator(const RelativePoseCorrespondences& data,const PoseSolverOptions& options,
        const RelativeSolveBudget* budget)
        : PoseEstimatorAdapter(data.size(),3,3,options),data_(data),budget_(budget) {}
    void refine_model(poselib::CameraPose* model) const {
        PoseEstimatorAdapter::refine_model(model,budget_ ? &budget_->deadline : nullptr);
    }
// 三对方向构造 sum(b1*b2^T)，SVD 解 Wahba；至少两个独立方向才允许生成旋转。
    void generate_models(std::vector<poselib::CameraPose>* models) {
        detail::ScopedPoseTimer timer(timing_.generationMs);
        const auto& sample=drawMinimalSample();
        Eigen::Matrix3d covariance=Eigen::Matrix3d::Zero();
        for(auto i:sample) covariance+=data_[i].ray_S1.direction*data_[i].ray_S2.direction.transpose();
        Eigen::JacobiSVD<Eigen::Matrix3d> svd(covariance,Eigen::ComputeFullU|Eigen::ComputeFullV);
        if(svd.singularValues()[0]<=1e-12 || svd.singularValues()[1]<=options_.rankTolerance*svd.singularValues()[0]) return;
        Eigen::Matrix3d sign=Eigen::Matrix3d::Identity();
// 当 U*V^T 为反射时翻转最后轴，保证输出矩阵行列式 +1，落在 SO(3)。
        sign(2,2)=(svd.matrixU()*svd.matrixV().transpose()).determinant()<0?-1.0:1.0;
        const Eigen::Matrix3d rotation=svd.matrixU()*sign*svd.matrixV().transpose();
        const detail::Pose pose(Eigen::Vector3d::Zero(),Eigen::Quaterniond(rotation));
        const auto model=detail::toPoseLib(pose);
        if(detail::validModel(model)) { models->push_back(model); ++generatedModels; }
    }
protected:
    double angularError(const detail::Pose& pose,std::size_t i) const override {
        return detail::angle(pose.C()*data_[i].ray_S2.direction,data_[i].ray_S1.direction);
    }
    bool residualForMatch(const detail::Pose& pose,std::size_t i,Eigen::VectorXd& residual) const override {
        Eigen::Vector3d value;
        if(!detail::sphericalResidual(pose.C()*data_[i].ray_S2.direction,data_[i].ray_S1.direction,value)) return false;
        residual=value; return true;
    }
    bool hasAnalyticLinearization() const override { return options_.analyticRotationJacobians; }
// 旋转后的 b2 位于 S1，球面 log 对其求导；平移三列精确为零，旋转列依左乘增量求叉乘。
    bool linearizeMatch(const detail::Pose& pose,std::size_t i,Eigen::VectorXd& residual,Eigen::MatrixXd& J) const override {
        const Eigen::Vector3d predicted=pose.C()*data_[i].ray_S2.direction;
        Eigen::Vector3d value; Eigen::Matrix3d D;
        if(!detail::sphericalLinearization(predicted,data_[i].ray_S1.direction,value,D)) return false;
        residual=value; J.resize(3,6); J.leftCols<3>().setZero();
// Pose::oplus left-multiplies rotation. Translation is constrained to zero,
// so its three columns vanish exactly; observable rank is still three.
        J.rightCols<3>()=-D*detail::crossMatrix(predicted); return J.allFinite();
    }
// 每个候选步显式清零平移，防止六维数值结构中的无约束平移混入结果。
    bool constrain(detail::Pose& pose) const override {
        const Eigen::Quaterniond rotation=pose.q(); pose.set(Eigen::Vector3d::Zero(),rotation);
        return detail::validPose(pose);
    }
private:
    const RelativePoseCorrespondences& data_;
    const RelativeSolveBudget* budget_;
};
}
PoseSolverResult RotationPoseSolver::solve(const RelativePoseCorrespondences& correspondences,
    const kinematics::Transformation* initialT_S1S2) const {
    return solve(correspondences,initialT_S1S2,nullptr);
}
PoseSolverResult RotationPoseSolver::solve(const RelativePoseCorrespondences& correspondences,
    const kinematics::Transformation* initialT_S1S2, const RelativeSolveBudget* budget) const {
    PoseSolverResult result;
    if(!detail::validOptions(options_) || (initialT_S1S2 && !detail::validPose(*initialT_S1S2))) return result;
    auto data=correspondences;
    for(auto& item:data) if(!detail::normalizeRay(item.ray_S1) || !detail::normalizeRay(item.ray_S2)) return result;
    if(data.size()<std::max<std::size_t>(3,options_.minInliers)) {
        result.status=SolverStatus::InsufficientCorrespondences; return result;
    }
    RotationEstimator estimator(data,options_,budget); poselib::CameraPose best;
    auto ransac=options_.ransac; ransac.score_initial_model=initialT_S1S2!=nullptr;
    if(initialT_S1S2) best=detail::toPoseLib(detail::Pose(Eigen::Vector3d::Zero(),initialT_S1S2->q()));
    if (!budget) {
        const auto stats=poselib::ransac(estimator,ransac,&best);
        return estimator.finish(best,stats,3,false);
    }
    if(initialT_S1S2 && (budget->inertialProposals || budget->inertialRotation) && !budget->recovery && !budget->expired()) {
        auto verified=estimator.verifyPrediction(best,3,false,&budget->deadline);
        if(verified.success()) return verified;
        const auto stats=detail::runMotionRansac(estimator,ransac,&best,*budget);
        return estimator.finish(best,stats,3,false);
    }
    const auto stats=detail::runBudgetedRansac(estimator,ransac,&best,*budget,
        std::max<std::size_t>(3,options_.minInliers),false);
    return estimator.finish(best,stats,3,false);
}
} }
