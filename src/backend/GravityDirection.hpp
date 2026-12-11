/*
 * 中文阅读导引：GravityDirection.hpp
 * 全局重力方向变量的球面约束与弱方向先验；方向是单位三向量，实际可优化自由度为二维。
 * 重力模长留在 IMU 参数中，方向快照供状态/全局输出使用；这里的符号应结合 ImuError 中 -g 的运动残差阅读。
 */
#pragma once
#include <ceres/sphere_manifold.h>
#include <ceres/sized_cost_function.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <utility>

namespace cgmli::backend {
using GravityDirectionManifold = ::ceres::SphereManifold<3>;
// Unit vector SUBTRACTED by the IMU dynamics. Physical gravity is -g*direction.
// The estimator/map frame stays fixed; output may be rotated into an Up-aligned frame.
inline bool validGravityDirection(const Eigen::Vector3d& direction) {
    return direction.allFinite() && std::abs(direction.squaredNorm()-1.0)<1e-6;
}
inline Eigen::Matrix3d gravityAlignedRotation(const Eigen::Vector3d& direction) {
    return Eigen::Quaterniond::FromTwoVectors(direction,Eigen::Vector3d::UnitZ()).toRotationMatrix();
}
// A chord-distance prior has the requested angular standard deviation locally.
// It anchors only direction, never gravity magnitude or yaw.
class GravityDirectionPrior final:public ::ceres::SizedCostFunction<3,3> {
public:
    GravityDirectionPrior(Eigen::Vector3d reference,double sigma):reference_(std::move(reference)),invSigma_(1.0/sigma) {}
    bool Evaluate(double const* const* x,double* residual,double** jacobians) const override {
        Eigen::Map<Eigen::Vector3d> r(residual);r=invSigma_*(Eigen::Map<const Eigen::Vector3d>(x[0])-reference_);
        if(jacobians && jacobians[0]) {Eigen::Map<Eigen::Matrix<double,3,3,Eigen::RowMajor>> J(jacobians[0]);J=invSigma_*Eigen::Matrix3d::Identity();}
        return r.allFinite();
    }
private:
    Eigen::Vector3d reference_;
    double invSigma_;
};
}
