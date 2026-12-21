/*
 * 中文阅读导引：MarginalizationPrior.cpp
 * 冻结历史信息的平方根先验，保存参考值、局部维度和 A/r0，而不再持有被消去的原始测量。
 * 残差 r=r0+A*boxminus(x,x_ref)，A^T A 与 A^T r0 对应保留子空间的信息矩阵和梯度。
 * 历史线性化不随新状态重做；当前流形 boxminus 的导数仍须计算，再转换为 Ceres 要求的环境 Jacobian。
 */
#include "MarginalizationPrior.hpp"
#include "LeftSE3Manifold.hpp"
#include <array>
#include <cmath>
#include <stdexcept>

namespace cgmli { namespace backend {
namespace {
Eigen::Matrix3d inverseLeftJacobianSO3(const Eigen::Vector3d& t) {
    const double a2 = t.squaredNorm();
    const Eigen::Matrix3d W = skew(t);
    const double c = a2 < 1e-10 ? 1.0 / 12.0 + a2 / 720.0
        : (1.0 - 0.5 * std::sqrt(a2) / std::tan(0.5 * std::sqrt(a2))) / a2;
    return Eigen::Matrix3d::Identity() - 0.5 * W + c * (W * W);
}
Eigen::Matrix<double, 6, 6> inverseLeftJacobianSE3(const Eigen::Matrix<double, 6, 1>& delta) {
    const Eigen::Vector3d rho = delta.head<3>();
    const Eigen::Vector3d theta = delta.tail<3>();
    const double a2 = theta.squaredNorm();
    const Eigen::Matrix3d W = skew(theta);
    const Eigen::Matrix3d W2 = W * W;
    const Eigen::Matrix3d R = skew(rho);
    const Eigen::Matrix3d Jinv = inverseLeftJacobianSO3(theta);
    double c1, c2, c3;
    if (a2 < 1e-8) {
        c1 = 1.0 / 6.0 - a2 / 120.0 + (a2 * a2) / 5040.0;
        c2 = 1.0 / 24.0 - a2 / 720.0;
        c3 = 1.0 / 120.0 - a2 / 2520.0;
    } else {
        const double a = std::sqrt(a2);
        const double s = std::sin(a);
        const double c = std::cos(a);
        const double a3 = a2 * a;
        const double a4 = a2 * a2;
        const double a5 = a4 * a;
        c1 = (a - s) / a3;
        c2 = (a2 + 2.0 * c - 2.0) / (2.0 * a4);
        c3 = (2.0 * a - 3.0 * s + a * c) / (2.0 * a5);
    }
    const Eigen::Matrix3d WR = W * R;
    const Eigen::Matrix3d RW = R * W;
    const Eigen::Matrix3d WRW = WR * W;
    const Eigen::Matrix3d Q = 0.5 * R + c1 * (WR + RW + WRW)
        + c2 * (W2 * R + R * W2 - 3.0 * WRW)
        + c3 * (WR * W2 + W2 * RW);
    Eigen::Matrix<double, 6, 6> out = Eigen::Matrix<double, 6, 6>::Zero();
    out.topLeftCorner<3, 3>() = Jinv;
    out.topRightCorner<3, 3>() = -Jinv * Q * Jinv;
    out.bottomRightCorner<3, 3>() = Jinv;
    return out;
}
}
MarginalizationPrior::MarginalizationPrior(const std::vector<ParameterBlock>& reference,
    const Eigen::MatrixXd& A, const Eigen::VectorXd& r0) : A_(A), r0_(r0) {
    int n=0;
    // Copy numeric references rather than retaining pointers to slots that the window
    // will erase. Shared manifold implementations are expected to be immutable.
    for (const auto& p : reference) {
        if (!p.valid()) throw std::invalid_argument("invalid marginalization reference");
        keys_.push_back(p.key); references_.push_back(p.value); manifolds_.push_back(p.manifold);
        ManifoldKind kind = ManifoldKind::Generic;
        if (!p.manifold) kind = ManifoldKind::Euclidean;
        else if (dynamic_cast<const LeftSE3Manifold*>(p.manifold.get())) kind = ManifoldKind::LeftSE3;
        else if (dynamic_cast<const LeftSO3Manifold*>(p.manifold.get())) kind = ManifoldKind::LeftSO3;
        manifoldKinds_.push_back(kind);
        tangentSizes_.push_back(p.tangentSize()); offsets_.push_back(n); n+=p.tangentSize();
        mutable_parameter_block_sizes()->push_back(static_cast<int32_t>(p.value.size()));
    }
    if (A.rows()<=0 || A.cols()!=n || A.rows()!=r0.size() || !A.allFinite() || !r0.allFinite())
        throw std::invalid_argument("invalid square-root marginalization prior");
    set_num_residuals(static_cast<int>(A.rows()));
}
// 先用各块流形求相对固定参考的 boxminus，再计算冻结线性残差。
// 流形块的导数需同时考虑当前点到参考图表的变化与环境 lift；不是重新线性化已消去的历史测量。
bool MarginalizationPrior::Evaluate(double const* const* x, double* residuals, double** jacobians) const {
    // Displacement is geometric: poses use Log(T_current*T_reference^-1), not raw
    // subtraction of translation/quaternion coefficients. Euclidean blocks subtract.
    std::array<double, 512> stackDelta;
    Eigen::VectorXd heapDelta;
    double* deltaPtr = stackDelta.data();
    if (A_.cols() > 512) {
        heapDelta.resize(A_.cols());
        deltaPtr = heapDelta.data();
    }
    Eigen::Map<Eigen::VectorXd> delta(deltaPtr, A_.cols());
    for (size_t i=0;i<keys_.size();++i) {
        const int a=parameter_block_sizes()[i], t=tangentSizes_[i], o=offsets_[i];
        if (!Eigen::Map<const Eigen::VectorXd>(x[i],a).allFinite()) return false;
        if (manifolds_[i]) {
            if (!manifolds_[i]->Minus(x[i], references_[i].data(), deltaPtr+o)) return false;
        } else delta.segment(o,t)=Eigen::Map<const Eigen::VectorXd>(x[i],a)-references_[i];
    }
    Eigen::Map<Eigen::VectorXd> r(residuals,num_residuals());
    r.noalias() = r0_+A_*delta;
    if (!r.allFinite()) return false;
    if (!jacobians) return true;
    for (size_t i=0;i<keys_.size();++i) {
        if (!jacobians[i]) continue;
        const int a=parameter_block_sizes()[i], t=tangentSizes_[i], o=offsets_[i];
        Eigen::Map<Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>> j(jacobians[i],num_residuals(),a);
        // For Euclidean blocks the chart derivative is identity; selecting A columns
        // gives the exact ambient derivative without finite differences.
        if (manifoldKinds_[i] == ManifoldKind::Euclidean) { j=A_.middleCols(o,t); continue; }
        if (manifoldKinds_[i] == ManifoldKind::LeftSE3 && a == 7 && t == 6) {
            const Eigen::Matrix<double, 6, 6> D = inverseLeftJacobianSE3(delta.segment<6>(o));
            Eigen::Matrix<double, 6, 7, Eigen::RowMajor> lift;
            if (!manifolds_[i]->MinusJacobian(x[i], lift.data())) return false;
            const Eigen::Matrix<double, 6, 7> combined = D * lift;
            j.noalias() = A_.middleCols(o, 6) * combined;
            if (!j.allFinite()) return false;
            continue;
        }
        if (manifoldKinds_[i] == ManifoldKind::LeftSO3 && a == 4 && t == 3) {
            const Eigen::Matrix3d D = inverseLeftJacobianSO3(delta.segment<3>(o));
            Eigen::Matrix<double, 3, 4, Eigen::RowMajor> lift;
            if (!manifolds_[i]->MinusJacobian(x[i], lift.data())) return false;
            const Eigen::Matrix<double, 3, 4> combined = D * lift;
            j.noalias() = A_.middleCols(o, 3) * combined;
            if (!j.allFinite()) return false;
            continue;
        }
        // Generic manifolds (e.g. S2 gravity direction) fall back to central tangent differences.
        std::array<double, 6> stepBuf{};
        std::array<double, 7> ypBuf{}, ymBuf{};
        std::array<double, 6> dpBuf{}, dmBuf{};
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> D(t,t);
        constexpr double h=1e-7;
        for (int c=0;c<t;++c) {
            stepBuf[c]=h;
            if (!manifolds_[i]->Plus(x[i],stepBuf.data(),ypBuf.data())) return false;
            stepBuf[c]=-h;
            if (!manifolds_[i]->Plus(x[i],stepBuf.data(),ymBuf.data())) return false;
            stepBuf[c]=0;
            if (!manifolds_[i]->Minus(ypBuf.data(),references_[i].data(),dpBuf.data())
                || !manifolds_[i]->Minus(ymBuf.data(),references_[i].data(),dmBuf.data())) return false;
            for (int row = 0; row < t; ++row) D(row, c) = (dpBuf[row] - dmBuf[row]) / (2 * h);
        }
        Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor> lift(t,a);
        if (!manifolds_[i]->MinusJacobian(x[i],lift.data())) return false;
        const Eigen::MatrixXd combined = D * lift;
        j.noalias() = A_.middleCols(o,t)*combined;
        if (!j.allFinite()) return false;
    }
    return true;
}
bool MarginalizationPrior::diagnose(double const* const* x,std::vector<BlockDiagnostic>& blocks,
    double& frozenResidualNorm,double& totalResidualNorm) const {
    blocks.clear(); Eigen::VectorXd delta(A_.cols());
    for(size_t i=0;i<keys_.size();++i) {
        const int a=parameter_block_sizes()[i],t=tangentSizes_[i],o=offsets_[i];
        if(!Eigen::Map<const Eigen::VectorXd>(x[i],a).allFinite()) return false;
        if(manifolds_[i]) {
            if(!manifolds_[i]->Minus(x[i],references_[i].data(),delta.data()+o)) return false;
        } else delta.segment(o,t)=Eigen::Map<const Eigen::VectorXd>(x[i],a)-references_[i];
    }
    const Eigen::VectorXd residual=r0_+A_*delta;
    if(!residual.allFinite()) return false;
    frozenResidualNorm=r0_.norm(); totalResidualNorm=residual.norm();
    for(size_t i=0;i<keys_.size();++i) {
        BlockDiagnostic d; d.key=keys_[i]; const int o=offsets_[i],t=tangentSizes_[i];
        d.contributionNorm=(A_.middleCols(o,t)*delta.segment(o,t)).norm();
        d.referenceGradientNorm=(A_.middleCols(o,t).transpose()*residual).norm();
        if(t==6 && manifolds_[i]) { d.translationDelta=delta.segment<3>(o).norm(); d.rotationDelta=delta.segment<3>(o+3).norm(); }
        if(d.key.kind==BlockKind::SpeedBias && t==9) {
            d.velocityDelta=delta.segment<3>(o).norm(); d.gyroBiasDelta=delta.segment<3>(o+3).norm(); d.accelBiasDelta=delta.segment<3>(o+6).norm();
        }
        blocks.push_back(d);
    }
    return true;
}
} }
