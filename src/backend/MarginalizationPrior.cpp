/*
 * 中文阅读导引：MarginalizationPrior.cpp
 * 冻结历史信息的平方根先验，保存参考值、局部维度和 A/r0，而不再持有被消去的原始测量。
 * 残差 r=r0+A*boxminus(x,x_ref)，A^T A 与 A^T r0 对应保留子空间的信息矩阵和梯度。
 * 历史线性化不随新状态重做；当前流形 boxminus 的导数仍须计算，再转换为 Ceres 要求的环境 Jacobian。
 */
#include "MarginalizationPrior.hpp"
#include "LeftSE3Manifold.hpp"
#include <stdexcept>

namespace cgmli { namespace backend {
MarginalizationPrior::MarginalizationPrior(const std::vector<ParameterBlock>& reference,
    const Eigen::MatrixXd& A, const Eigen::VectorXd& r0) : A_(A), r0_(r0) {
    int n=0;
    // Copy numeric references rather than retaining pointers to slots that the window
    // will erase. Shared manifold implementations are expected to be immutable.
    for (const auto& p : reference) {
        if (!p.valid()) throw std::invalid_argument("invalid marginalization reference");
        keys_.push_back(p.key); references_.push_back(p.value); manifolds_.push_back(p.manifold);
        tangentSizes_.push_back(p.tangentSize()); offsets_.push_back(n); n+=p.tangentSize();
        mutable_parameter_block_sizes()->push_back(static_cast<int32_t>(p.value.size()));
    }
    if (A.rows()<=0 || A.cols()!=n || A.rows()!=r0.size() || !A.allFinite() || !r0.allFinite())
        throw std::invalid_argument("invalid square-root marginalization prior");
    set_num_residuals(static_cast<int>(A.rows()));
    if(n<=maxCachedColumns) {
        // Reuse the *truncated* square root, never the unprojected Schur
        // complement. This keeps discarded gauge modes out of later priors.
        normal_=Eigen::MatrixXd::Zero(n,n);
        normal_.selfadjointView<Eigen::Lower>().rankUpdate(A_.transpose());
        normal_.triangularView<Eigen::StrictlyUpper>()=normal_.transpose();
    }
}
// 先用各块流形求相对固定参考的 boxminus，再计算冻结线性残差。
// 流形块的导数需同时考虑当前点到参考图表的变化与环境 lift；不是重新线性化已消去的历史测量。
bool MarginalizationPrior::Evaluate(double const* const* x, double* residuals, double** jacobians) const {
    // Displacement is geometric: poses use Log(T_current*T_reference^-1), not raw
    // subtraction of translation/quaternion coefficients. Euclidean blocks subtract.
    Eigen::VectorXd delta(A_.cols());
    for (size_t i=0;i<keys_.size();++i) {
        const int a=parameter_block_sizes()[i], t=tangentSizes_[i], o=offsets_[i];
        if (!Eigen::Map<const Eigen::VectorXd>(x[i],a).allFinite()) return false;
        if (manifolds_[i]) {
            if (!manifolds_[i]->Minus(x[i], references_[i].data(), delta.data()+o)) return false;
        } else delta.segment(o,t)=Eigen::Map<const Eigen::VectorXd>(x[i],a)-references_[i];
    }
    Eigen::Map<Eigen::VectorXd> r(residuals,num_residuals());
    r = r0_+A_*delta;
    if (!r.allFinite()) return false;
    if (!jacobians) return true;
    for (size_t i=0;i<keys_.size();++i) {
        if (!jacobians[i]) continue;
        const int a=parameter_block_sizes()[i], t=tangentSizes_[i], o=offsets_[i];
        Eigen::Map<Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>> j(jacobians[i],num_residuals(),a);
        // For Euclidean blocks the chart derivative is identity; selecting A columns
        // gives the exact ambient derivative without finite differences.
        if (!manifolds_[i]) { j=A_.middleCols(o,t); continue; }
        Eigen::MatrixXd D(t,t);
        if(!chartJacobian(i,x[i],delta,D)) return false;
        Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor> lift(t,a);
        // D differentiates boxminus along current tangent increments. Ceres expects
        // ambient Jacobians, so lift back using MinusJacobian(current). Its subsequent
        // multiplication by PlusJacobian(current) recovers A_block*D, not A_block twice.
        if (!manifolds_[i]->MinusJacobian(x[i],lift.data())) return false;
        j = A_.middleCols(o,t)*D*lift;
        if (!j.allFinite()) return false;
    }
    return true;
}
bool MarginalizationPrior::chartJacobian(size_t i,const double* x,const Eigen::VectorXd& delta,Eigen::MatrixXd& D) const {
    const int a=parameter_block_sizes()[i],t=tangentSizes_[i],o=offsets_[i];
    if(dynamic_cast<const LeftSE3Manifold*>(manifolds_[i].get()) && delta.segment<3>(o+3).squaredNorm()<0.01) {
        // d Log(Exp(epsilon) Exp(delta)) / d epsilon at zero. The off-diagonal
        // block transports translation as well. Keep the numerical path for
        // large rotations and other manifolds.
        using Mat6=Eigen::Matrix<double,6,6>;
        Mat6 ad=Mat6::Zero();
        ad.topLeftCorner<3,3>()=skew(delta.segment<3>(o+3));
        ad.bottomRightCorner<3,3>()=ad.topLeftCorner<3,3>();
        ad.topRightCorner<3,3>()=skew(delta.segment<3>(o));
        const Mat6 a2=ad*ad,a4=a2*a2;
        D=Mat6::Identity()-0.5*ad+a2/12.0-a4/720.0+(a4*a2)/30240.0-(a4*a4)/1209600.0;
        return D.allFinite();
    }
    Eigen::VectorXd step=Eigen::VectorXd::Zero(t), yp(a),ym(a),dp(t),dm(t);
    constexpr double h=1e-7;
    for (int c=0;c<t;++c) {
        step[c]=h;
        if (!manifolds_[i]->Plus(x,step.data(),yp.data())) return false;
        step[c]=-h;
        if (!manifolds_[i]->Plus(x,step.data(),ym.data())) return false;
        step[c]=0;
        if (!manifolds_[i]->Minus(yp.data(),references_[i].data(),dp.data())
            || !manifolds_[i]->Minus(ym.data(),references_[i].data(),dm.data())) return false;
        D.col(c)=(dp-dm)/(2*h);
    }
    return D.allFinite();
}

bool MarginalizationPrior::accumulate(const BackendGraph& graph,const std::vector<int>& destination,
    Eigen::MatrixXd& H,Eigen::VectorXd& b,double& squaredNorm) const {
    Eigen::VectorXd delta(A_.cols());
    for(size_t i=0;i<keys_.size();++i) {
        const auto& x=graph.blocks.at(keys_[i]).value;
        if(manifolds_[i]) {
            if(!manifolds_[i]->Minus(x.data(),references_[i].data(),delta.data()+offsets_[i])) return false;
        } else delta.segment(offsets_[i],tangentSizes_[i])=x-references_[i];
    }
    const Eigen::VectorXd r=r0_+A_*delta;
    squaredNorm=r.squaredNorm();
    Eigen::VectorXd g=A_.transpose()*r;
    Eigen::MatrixXd current=normal_;
    // D is block diagonal. Only transform the rows/columns in changed charts.
    for(size_t i=0;i<keys_.size();++i) if(manifolds_[i]) {
        const int t=tangentSizes_[i],o=offsets_[i];
        Eigen::MatrixXd D(t,t);
        if(!chartJacobian(i,graph.blocks.at(keys_[i]).value.data(),delta,D)) return false;
        current.middleCols(o,t)=(current.middleCols(o,t)*D).eval();
        current.middleRows(o,t)=(D.transpose()*current.middleRows(o,t)).eval();
        g.segment(o,t)=(D.transpose()*g.segment(o,t)).eval();
    }
    if(!std::isfinite(squaredNorm) || !g.allFinite() || !current.allFinite()) return false;
    for(size_t i=0;i<keys_.size();++i) {
        b.segment(destination[i],tangentSizes_[i])+=g.segment(offsets_[i],tangentSizes_[i]);
        for(size_t j=0;j<keys_.size();++j)
            H.block(destination[i],destination[j],tangentSizes_[i],tangentSizes_[j])+=
                current.block(offsets_[i],offsets_[j],tangentSizes_[i],tangentSizes_[j]);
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
