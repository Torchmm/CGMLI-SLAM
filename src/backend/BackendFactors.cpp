/*
 * 中文阅读导引：BackendFactors.cpp
 * 后端通用因子工厂：把参数参考值和速度静止约束包装为 FactorRecord，供窗口管理器装图。
 * 参数先验使用块自身的局部坐标，速度静止项只约束 SpeedBias 的世界系速度前三维；
 * 传入的平方根信息矩阵直接白化残差，统计门限作用于白化后的平方范数。
 */
#include "BackendFactors.hpp"
#include "MarginalizationPrior.hpp"
#include <ceres/sized_cost_function.h>
#include <stdexcept>

namespace cgmli { namespace backend {
namespace {
class VelocityZupt final : public ::ceres::SizedCostFunction<3,9> {
public:
    explicit VelocityZupt(const Eigen::Matrix3d& S) : S_(S) {}
    bool Evaluate(double const* const* x, double* r, double** j) const override {
        // SB ordering is [v_W(3), bg(3), ba(3)]. The measurement is v_W=0;
        // whitening is applied here, before the manager's NIS gate and any robust loss.
        Eigen::Map<Eigen::Vector3d> out(r); out=S_*Eigen::Map<const Eigen::Vector3d>(x[0]);
        if (j && j[0]) {
            // Ambient and tangent sizes coincide for Euclidean SB. Bias columns are zero.
            Eigen::Map<Eigen::Matrix<double,3,9,Eigen::RowMajor>> J(j[0]);
            J.setZero(); J.leftCols<3>()=S_;
        }
        return out.allFinite();
    }
private:
    Eigen::Matrix3d S_;
};
}
// 显式参数先验复用冻结参考残差，但以普通因子存在；只有与退出变量关联时才被 Schur 吸入 graph.prior。
// S 的列数按切空间维度检查，参考残差设为零，故局部残差为 S*boxminus(x,ref)。
FactorRecord makeParameterPrior(const ParameterBlock& ref, const Eigen::MatrixXd& S, FactorKind kind) {
    // Reuse the frozen-reference residual implementation, but submit it as a normal
    // explicit constraint. It is only absorbed into graph.prior when incident to eviction.
    if (!ref.valid() || S.cols()!=ref.tangentSize() || S.rows()<=0 || !S.allFinite()
        || kind==FactorKind::Marginalization || kind==FactorKind::Visual || kind==FactorKind::Lidar)
        throw std::invalid_argument("invalid parameter prior");
    FactorRecord f; f.kind=kind; f.keys={ref.key};
    f.cost=std::make_shared<MarginalizationPrior>(std::vector<ParameterBlock>{ref},S,Eigen::VectorXd::Zero(S.rows()));
    return f;
}
FactorRecord makeVelocityZupt(StateId id, const Eigen::Matrix3d& S, double threshold) {
    // Keep threshold configurable in squared Mahalanobis units; infinity explicitly
    // disables statistical rejection rather than selecting a hardcoded confidence level.
    if (!id.isInitialised() || !S.allFinite() || !(threshold>0)) throw std::invalid_argument("invalid velocity ZUPT");
    FactorRecord f; f.kind=FactorKind::Zupt; f.keys={BlockKey::speedBias(id)}; f.epochs={id};
    f.nisThreshold=threshold; f.cost=std::make_shared<VelocityZupt>(S); return f;
}
} }
